"""One bounded acquisition pass. Exit 0 after notification, 75 to retry later.

Used by launch_when_available.sh. Credentials use the ordinary boto3 chain;
there are no Codex calls. A durable intent and EC2 ClientToken protect retries.
"""

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
import uuid
from decimal import Decimal
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from benchmarks.prism.launch_payload import build_payload

RETRY = 75
CAPACITY_ERRORS = {"InsufficientInstanceCapacity", "VcpuLimitExceeded",
                   "InstanceLimitExceeded", "MaxSpotInstanceCountExceeded",
                   "SpotMaxPriceTooLow"}
TRANSIENT_ERRORS = {"RequestLimitExceeded", "Throttling", "ThrottlingException",
                    "InternalError", "InternalFailure", "ServiceUnavailable"}


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as output:
        os.chmod(temporary, 0o600)
        json.dump(value, output, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def log(message):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message, flush=True)


class AWS:
    def __init__(self, profile):
        self.session = boto3.Session(profile_name=profile)
        self.clients = {}

    def client(self, service, region):
        key = (service, region)
        if key not in self.clients:
            self.clients[key] = self.session.client(service, region_name=region, config=Config(
                connect_timeout=10, read_timeout=45,
                retries={"mode": "standard", "total_max_attempts": 2}))
        return self.clients[key]

    def call(self, service, region, operation, **params):
        return getattr(self.client(service, region), operation)(**params)

    def pages(self, service, region, operation, **params):
        return self.client(service, region).get_paginator(operation).paginate(**params)


class Launcher:
    def __init__(self, settings, aws):
        self.settings = settings
        self.aws = aws
        self.path = Path(settings["state"])
        self.deployment = json.loads(Path(settings["deployment"]).read_text())
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {"attempts": []}
        self.poll_reason = "No GPU was allocated in this polling pass."

    def persist(self):
        save(self.path, self.state)

    def notification_ready(self):
        attributes = self.aws.call("sns", "us-east-1", "get_subscription_attributes",
                                   SubscriptionArn=self.settings["subscription_arn"])["Attributes"]
        if (attributes.get("PendingConfirmation") != "false"
                or attributes.get("TopicArn") != self.settings["topic_arn"]
                or attributes.get("Endpoint") != self.settings["email"]
                or attributes.get("Protocol") != "email"):
            raise RuntimeError("Confirm the configured SNS email subscription before launching")

    def notify(self):
        if self.state.get("allocation_email_message_id"):
            return 0
        self.notification_ready()
        allocated = self.state["allocated_instance"]
        region, instance = allocated["region"], allocated["instance_id"]
        if self.deployment.get("startup_mode") == "manual":
            startup = ("No custom startup script was supplied. PRISM setup and benchmarks have not been started.\n"
                       "The instance is available for manual setup through AWS Systems Manager.\n")
            if self.deployment.get("max_lifetime_hours") is None:
                startup += "No automatic shutdown is scheduled. It remains running and billed until you stop it.\n"
        else:
            startup = ("The prepared PRISM bootstrap starts automatically, with original reference SLOs first.\n"
                       "This confirms allocation, not successful boot or benchmark completion.\n"
                       "The bootstrap schedules shutdown after four hours, or earlier on completion/failure.\n")
        body = (f"PRISM GPU host allocated: {instance}\nRegion: {region}\n"
                "Instance: g6.12xlarge (four NVIDIA L4 GPUs)\n"
                f"Purchase option: {allocated.get('purchase_option', 'see EC2 console')}\n"
                + startup +
                "The acquisition program has stopped launching; it will not replace this instance.\n"
                f"https://{region}.console.aws.amazon.com/ec2/home?region={region}"
                f"#InstanceDetails:instanceId={instance}\n")
        response = self.aws.call("sns", "us-east-1", "publish", TopicArn=self.settings["topic_arn"],
                                 Subject=f"PRISM: four-L4 host allocated ({instance})", Message=body)
        self.state["allocation_email_message_id"] = response["MessageId"]
        self.persist()
        log(f"Allocated {instance}; SNS accepted the email; acquisition finished")
        return 0

    def notify_failure(self, attempts, reason):
        """One status email per unsuccessful pass, not one per rejected zone."""
        self.notification_ready()
        allocated = self.state.get("allocated_instance")
        heading = (f"Host {allocated['instance_id']} was allocated, but its success notification is pending."
                   if allocated else "No four-L4 GPU host has been allocated.")
        if not allocated and self.state.get("pending_request"):
            heading = "The last launch response is unconfirmed; retries will use the same request."
        regions = sorted({a["region"] for a in attempts})
        region_names = {"us-east-1": "N. Virginia", "us-east-2": "Ohio", "us-west-2": "Oregon"}
        region_labels = ", ".join(f"{r} ({region_names.get(r, r)})" for r in regions)
        summary = (f"{len(attempts)} launch attempts across {len(regions)} AWS "
                   f"{'region' if len(regions) == 1 else 'regions'}: {region_labels}."
                   if attempts else "No new launch requests were sent in this pass.")
        details = "\n".join(
            f"- {a.get('purchase_option', 'spot')} | region {a['region']} | "
            f"{('availability zone ' + a['zone']) if a.get('zone') else 'AWS chooses the availability zone'}: {a['status']}"
            for a in attempts)
        body = (f"{heading}\nChecked: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n\n"
                f"{reason}\n\n{summary}\n{details}\n\n"
                "Availability zones (the trailing letters a, b, etc.) are locations within a region.\n"
                "These attempts share that region's quota; only one host is requested at a time.\n"
                "The program will check again in 30 minutes and email the next outcome.\n"
                + ("Oregon On-Demand only: $4.6016/hour.\n" if self.settings.get("on_demand_only") else
                   "Spot limit: $2.50/hour. Oregon On-Demand limit: $4.6016/hour.\n") +
                "At most one host will be allocated, with the existing four-hour shutdown.\n"
                "Ambiguous launch responses retain their original request; no second host is launched.\n"
                "To stop: systemctl --user disable --now prism-acquire.service\n")
        response = self.aws.call("sns", "us-east-1", "publish", TopicArn=self.settings["topic_arn"],
            Subject="PRISM: launch check unsuccessful; retrying in 30 minutes", Message=body)
        self.state["last_poll_email"] = {"message_id": response["MessageId"], "sent_at": time.time(),
                                        "reason": reason, "attempt_count": len(attempts)}
        self.persist()
        log("SNS accepted the unsuccessful-pass email; next check in 30 minutes")

    def run_pass(self, check=False):
        if check:
            return self.cycle(check=True)
        first_attempt = len(self.state["attempts"])
        retrying_pending = bool(self.state.get("pending_request"))
        try:
            result = self.cycle()
        except (ClientError, BotoCoreError, RuntimeError, ValueError, OSError) as error:
            # Preserve all launch guards and intents. Report the blocked pass and
            # recheck later; a blocked pass never bypasses reconciliation.
            if isinstance(error, ClientError):
                reason = f"AWS error {error.response['Error']['Code']}: {error.response['Error'].get('Message', '')}"
            elif isinstance(error, BotoCoreError):
                reason = f"AWS SDK error: {type(error).__name__}. Saved launch intent retained."
            else:
                reason = str(error)
            self.poll_reason = reason
            log(reason)
            result = RETRY
        if (result == RETRY and not self.state.get("allocation_email_message_id")
                and self.settings.get("email_failures", False)):
            attempts = self.state["attempts"][first_attempt:]
            if not attempts and retrying_pending:
                attempts = self.state["attempts"][-1:]
            try:
                self.notify_failure(attempts, self.poll_reason)
            except (ClientError, BotoCoreError, RuntimeError, ValueError, OSError) as error:
                log(f"Could not send the polling-status email: {type(error).__name__}; retrying next pass")
        return result

    def inventory(self):
        owned, active = [], []
        for region in self.deployment["regions"]:
            for page in self.aws.pages("ec2", region, "describe_instances", Filters=[
                    {"Name": "instance-type", "Values": ["g6.12xlarge"]}]):
                for reservation in page["Reservations"]:
                    for instance in reservation["Instances"]:
                        if instance["InstanceId"] == self.settings.get("replacement_for"):
                            if instance["State"]["Name"] != "terminated":
                                raise RuntimeError("The authorized replacement's previous host is not terminated")
                            # Only this explicitly approved predecessor is exempt.
                            # Any other campaign allocation still consumes the allowance.
                            continue
                        tags = {t["Key"]: t["Value"] for t in instance.get("Tags", [])}
                        if tags.get("Project") == "cs243-prism" and tags.get("Campaign") == "prism-20261112":
                            owned.append({"region": region, "instance_id": instance["InstanceId"],
                                          "purchase_option": instance.get("InstanceLifecycle", "on-demand")})
                        elif instance["State"]["Name"] != "terminated":
                            active.append(instance["InstanceId"])
            for page in self.aws.pages("ec2", region, "describe_spot_instance_requests", Filters=[
                    {"Name": "state", "Values": ["open", "active"]}]):
                active.extend(r["SpotInstanceRequestId"] for r in page["SpotInstanceRequests"]
                              if r.get("LaunchSpecification", {}).get("InstanceType") == "g6.12xlarge")
        return owned, active

    def candidates(self):
        spot, ondemand = [], []
        spot_regions = {} if self.settings.get("on_demand_only") else self.deployment["regions"]
        for region, regional in spot_regions.items():
            quota = self.aws.call("service-quotas", region, "get_service_quota", ServiceCode="ec2",
                                  QuotaCode="L-3819A6DF")["Quota"]["Value"]
            if quota >= 48:
                prices = self.aws.call("ec2", region, "describe_spot_price_history",
                    InstanceTypes=["g6.12xlarge"], ProductDescriptions=["Linux/UNIX"],
                    StartTime=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                for price in prices["SpotPriceHistory"]:
                    zone = price["AvailabilityZone"]
                    cost = Decimal(price["SpotPrice"])
                    if zone in regional["subnets"] and cost <= Decimal("2.50"):
                        spot.append((cost, region, zone, "spot"))
        authorization = self.deployment.get("on_demand_authorization", {})
        if authorization.get("region") == "us-west-2":
            region = "us-west-2"
            quota = self.aws.call("service-quotas", region, "get_service_quota", ServiceCode="ec2",
                                  QuotaCode="L-DB2E81BA")["Quota"]["Value"]
            if quota >= 48:
                rates = set()
                filters = [("instanceType", "g6.12xlarge"), ("regionCode", region),
                           ("operatingSystem", "Linux"), ("tenancy", "Shared"),
                           ("preInstalledSw", "NA"), ("capacitystatus", "Used")]
                for page in self.aws.pages("pricing", "us-east-1", "get_products",
                        ServiceCode="AmazonEC2", Filters=[{"Type": "TERM_MATCH", "Field": k, "Value": v}
                                                          for k, v in filters]):
                    for item in page["PriceList"]:
                        for term in json.loads(item)["terms"].get("OnDemand", {}).values():
                            rates.update(Decimal(d["pricePerUnit"]["USD"])
                                         for d in term["priceDimensions"].values() if d["unit"] == "Hrs")
                if len(rates) == 1 and Decimal("0") < next(iter(rates)) <= Decimal("4.6016"):
                    cost = next(iter(rates))
                    ondemand = [(cost, region, zone, "on-demand")
                                for zone in [None, *self.deployment["regions"][region]["subnets"]]]
        return sorted(set(spot)) + ondemand

    def attempt(self, pending):
        # Keep this exact request after ambiguous transport/server errors.
        response = self.aws.call("ec2", pending["region"], "run_instances", **pending["payload"])
        if len(response.get("Instances", [])) != 1:
            raise RuntimeError("Unexpected allocation response; reconcile intent before continuing")
        instance = response["Instances"][0]["InstanceId"]
        self.state["allocated_instance"] = {"region": pending["region"], "instance_id": instance,
                                             "purchase_option": pending["market"]}
        self.state["attempts"][-1]["status"] = "allocated"
        self.state.pop("pending_request", None)
        self.persist()  # Never send email before saving the successful allocation.
        return self.notify()

    def definitive_refusal(self, error):
        code = error.response["Error"]["Code"]
        if code not in CAPACITY_ERRORS or self.state.get("allocated_instance"):
            return False
        self.state["attempts"][-1]["status"] = code
        self.state.pop("pending_request", None)
        self.persist()
        log(f"Launch refused: {code}")
        return True

    def cycle(self, check=False):
        if self.state.get("allocation_email_message_id"):
            return 0
        account = self.aws.call("sts", "us-east-1", "get_caller_identity")["Account"]
        if account != self.settings["account_id"]:
            raise RuntimeError("AWS credentials belong to the wrong account")
        self.notification_ready()
        if self.state.get("allocated_instance"):
            return 0 if check else self.notify()
        owned, active = self.inventory()
        if len(owned) > 1:
            raise RuntimeError("Multiple campaign instances found; manual reconciliation required")
        if owned:
            if check:
                log(f"Existing allocation found: {owned[0]['instance_id']}")
                return 0
            self.state["allocated_instance"] = owned[0]
            self.state.pop("pending_request", None)
            if self.state["attempts"] and self.state["attempts"][-1]["status"] == "pending_reconciliation":
                self.state["attempts"][-1]["status"] = "allocated"
            self.persist()
            return self.notify()
        if active:
            self.poll_reason = "Existing four-L4 instance/request found; no additional launch was attempted."
            log(self.poll_reason)
            return RETRY
        pending = self.state.get("pending_request")
        if pending:
            if self.deployment.get("startup_mode") == "manual" and pending["payload"].get("UserData"):
                raise RuntimeError("Pending launch includes a startup script; reconcile it before manual-mode retries")
            if time.time() - pending["created"] > 6 * 3600:
                raise RuntimeError("Launch intent older than six hours; reconcile before retrying")
            if check:
                return 0
            try:
                return self.attempt(pending)
            except ClientError as error:
                if self.definitive_refusal(error):
                    self.poll_reason = "AWS definitively rejected the previously unconfirmed launch request."
                    return RETRY
                raise
        if any(a["status"] == "pending_reconciliation" for a in self.state["attempts"]):
            raise RuntimeError("Another launcher left a pending intent; manual reconciliation required")
        candidates = self.candidates()
        log(f"Checked account, email subscription and quotas; {len(candidates)} candidates within budget")
        if check:
            for cost, region, zone, market in candidates:
                build_payload(self.deployment, region, zone, market)
                log(f"Prepared {market} {region}/{zone or 'automatic'} at ${cost}/hour")
            return 0
        for cost, region, zone, market in candidates:
            payload = build_payload(self.deployment, region, zone, market)
            if self.settings.get("replacement_for"):
                for specification in payload["TagSpecifications"]:
                    specification["Tags"].append({"Key": "ReplacementFor",
                                                  "Value": self.settings["replacement_for"]})
            payload["ClientToken"] = "prism-acquire-" + uuid.uuid4().hex
            pending = {"region": region, "zone": zone, "market": market,
                       "created": time.time(), "payload": payload}
            self.state["pending_request"] = pending
            self.state["attempts"].append({"region": region, "zone": zone, "purchase_option": market,
                "client_token": payload["ClientToken"], "hourly_usd": str(cost),
                "payload_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
                "status": "pending_reconciliation"})
            self.persist()
            try:
                return self.attempt(pending)
            except ClientError as error:
                # EC2 errors are unmodeled; classify only definitive launch refusals.
                if not self.definitive_refusal(error):
                    raise
        self.poll_reason = ("Every launch request in this pass was rejected by AWS." if candidates else
                            "No candidate meets the current quota and approved price limits.")
        return RETRY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Read-only check; no launches or email")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    state_path = Path(settings["state"])
    state_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with state_path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return RETRY
            return Launcher(settings, AWS(settings.get("profile"))).run_pass(args.check)
    except ClientError as error:
        code = error.response["Error"]["Code"]
        log(f"AWS error {code}: {error.response['Error'].get('Message', '')}")
        return RETRY if code in TRANSIENT_ERRORS else 1
    except BotoCoreError as error:
        log(f"AWS SDK error: {type(error).__name__}; saved intent retained")
        return RETRY
    except (RuntimeError, ValueError, OSError) as error:
        log(str(error))
        return 1


if __name__ == "__main__":
    sys.exit(main())
