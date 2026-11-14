"""Retry starting one retained host; require an independently installed stop schedule."""

import argparse
import datetime
import fcntl
import json
import sys
import time
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from benchmarks.prism.acquire import AWS, CAPACITY_ERRORS, RETRY, Launcher, log


class Resumer(Launcher):
    def verify_guard(self):
        target = self.settings["resume_existing"]
        deadline = datetime.datetime.fromisoformat(target["deadline_utc"].replace("Z", "+00:00"))
        if deadline.tzinfo is None or deadline.timestamp() <= time.time() + 300:
            raise ValueError("Budget window expired or less than five minutes remain")
        guard = self.aws.call("scheduler", target["region"], "get_schedule",
                              Name=target["schedule_name"], GroupName=target["schedule_group"])
        expected = "at(" + deadline.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + ")"
        action = guard.get("Target", {})
        if (guard.get("State") != "ENABLED" or guard.get("ScheduleExpression") != expected
                or guard.get("ScheduleExpressionTimezone") != "UTC"
                or guard.get("FlexibleTimeWindow", {}).get("Mode") != "OFF"
                or action.get("Arn") != "arn:aws:scheduler:::aws-sdk:ec2:stopInstances"
                or action.get("RoleArn") != target["schedule_role_arn"]
                or json.loads(action.get("Input", "{}")) != {"InstanceIds": [target["instance_id"]]}):
            raise ValueError("External stop schedule does not match this host and budget deadline")

    def notify(self):
        if self.state.get("allocation_email_message_id"):
            return 0
        target = self.settings["resume_existing"]
        body = (f"PRISM GPU host resumed: {target['instance_id']}\n"
                f"Region: {target['region']}\nInstance: g6.12xlarge (four NVIDIA L4 GPUs)\n"
                "Purchase option: On-Demand, $4.6016/hour plus storage/network.\n"
                "EC2 reports running. This does not confirm OS, GPU, or benchmark readiness.\n"
                "The existing disk, models and results are retained.\n"
                "The allocator supplied no startup script and did not start any benchmark.\n"
                f"AWS automatic stop deadline: {target['deadline_utc']}.\n"
                "The acquisition program has finished and will not restart or replace this host.\n"
                f"https://{target['region']}.console.aws.amazon.com/ec2/home?region={target['region']}"
                f"#InstanceDetails:instanceId={target['instance_id']}\n")
        response = self.aws.call("sns", "us-east-1", "publish", TopicArn=self.settings["topic_arn"],
                                 Subject=f"PRISM: four-L4 host resumed ({target['instance_id']})", Message=body)
        self.state["allocation_email_message_id"] = response["MessageId"]
        self.persist()
        log("Existing host is running; SNS accepted success email; polling finished")
        return 0

    def cycle(self, check=False):
        if self.state.get("allocation_email_message_id"):
            return 0
        account = self.aws.call("sts", "us-east-1", "get_caller_identity")["Account"]
        if account != self.settings["account_id"]:
            raise ValueError("AWS credentials belong to the wrong account")
        self.notification_ready()
        self.verify_guard()
        target = self.settings["resume_existing"]
        response = self.aws.call("ec2", target["region"], "describe_instances",
                                 InstanceIds=[target["instance_id"]])
        instances = [i for r in response["Reservations"] for i in r["Instances"]]
        if (len(instances) != 1 or instances[0]["InstanceId"] != target["instance_id"]
                or instances[0]["InstanceType"] != "g6.12xlarge"
                or instances[0].get("InstanceLifecycle") == "spot"):
            raise ValueError("Retained host is not the expected On-Demand four-L4 instance")
        status = instances[0]["State"]["Name"]
        if check:
            log(f"Read-only check: retained host {status}; external stop deadline verified")
            return 0
        if status == "running":
            self.state["allocated_instance"] = {"instance_id": target["instance_id"],
                                                 "region": target["region"], "purchase_option": "on-demand"}
            self.persist()
            return self.notify()
        if status == "pending":
            self.state["start_accepted"] = True
            self.persist()
            log("Existing host is pending; waiting for running before emailing")
            return RETRY
        if status != "stopped":
            raise ValueError(f"Retained host is {status}; no automatic restart or replacement")
        if self.state.get("start_accepted") or self.state.get("start_intent"):
            raise ValueError("Host stopped after an accepted or unconfirmed start; reconcile before restarting")
        self.state["start_intent"] = {"instance_id": target["instance_id"], "created": time.time()}
        self.persist()
        try:
            self.aws.call("ec2", target["region"], "start_instances", InstanceIds=[target["instance_id"]])
        except ClientError as error:
            # StartInstances capacity refusals are unmodeled EC2 errors. Only a
            # definitive refusal permits another start attempt; timeouts retain intent.
            if error.response["Error"]["Code"] not in CAPACITY_ERRORS:
                raise
            self.state.pop("start_intent")
            self.state["last_capacity_error"] = error.response["Error"]["Code"]
            self.persist()
            log("Start refused for capacity; retrying next minute without email")
            return RETRY
        self.state["start_accepted"] = True
        self.persist()
        log("AWS accepted start of the retained host; awaiting running state")
        return RETRY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    path = Path(settings["state"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return RETRY
        try:
            return Resumer(settings, AWS(settings.get("profile"))).cycle(args.check)
        except (ValueError, KeyError) as error:
            log(str(error))
            return 1
        except (ClientError, BotoCoreError, RuntimeError, OSError) as error:
            log(f"Resume check blocked: {type(error).__name__}: {error}")
            return RETRY


if __name__ == "__main__":
    sys.exit(main())
