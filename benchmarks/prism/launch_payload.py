"""Prepare bounded EC2 requests for AWS MCP; never calls AWS from the shell.

Persistent intent prevents moving to another AZ/region after an ambiguous
response. A successful allocation permanently consumes this campaign's one
host allowance, even when that host later terminates.
"""

import argparse
import fcntl
import hashlib
import json
import shlex
import uuid
from decimal import Decimal
from pathlib import Path


def build_payload(deployment, region, zone, market="spot"):
    """Build the reviewed request without recording intent or contacting AWS."""
    if market not in ("spot", "on-demand"):
        raise ValueError("Unsupported purchase option")
    startup_mode = deployment.get("startup_mode", "benchmark")
    if startup_mode not in ("benchmark", "manual"):
        raise ValueError("Unsupported startup mode")
    manual = startup_mode == "manual"
    if manual and deployment.get("max_lifetime_hours", 4) is not None:
        raise ValueError("Manual startup has no shutdown timer; an explicitly user-managed lifetime is required")
    if not manual and deployment.get("max_lifetime_hours", 4) != 4:
        raise ValueError("The approved lifetime is four hours")
    if market == "on-demand":
        authorization = deployment.get("on_demand_authorization", {})
        if (region != authorization.get("region") or region != "us-west-2"
                or Decimal(authorization.get("hourly_usd", "0")) != Decimal("4.6016")
                or authorization.get("max_lifetime_hours") != deployment.get("max_lifetime_hours", 4)
                or authorization.get("max_successful_allocations") != 1):
            raise ValueError("Missing approved Oregon On-Demand budget")
    if not manual:
        if deployment.get("bundle_verified") is not True:
            raise ValueError("Upload and verify the immutable harness first")
        bundle = deployment["bundle"]
        bootstrap = Path(__file__).with_name("bootstrap.sh").read_text()
        if hashlib.sha256(bootstrap.encode()).hexdigest() != deployment["bootstrap_sha256"]:
            raise ValueError("Bootstrap differs from reviewed deployment")
        prefix = ("#!/usr/bin/env bash\nexport PRISM_BUNDLE_KEY=" + shlex.quote(bundle["key"]) +
                  "\nexport PRISM_BUNDLE_SHA256=" + shlex.quote(bundle["sha256"]) + "\n")
    regional = deployment["regions"][region]
    payload = {"ImageId": regional["ami"], "InstanceType": "g6.12xlarge", "MinCount": 1, "MaxCount": 1,
               "SecurityGroupIds": [regional["security_group"]],
               "IamInstanceProfile": {"Name": "cs243-hybrid-ssm-20261104"},
               "InstanceInitiatedShutdownBehavior": "stop" if manual else "terminate",
               "MetadataOptions": {"HttpTokens": "required", "HttpPutResponseHopLimit": 2},
               "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {
                   "VolumeSize": 200, "VolumeType": "gp3", "Encrypted": True, "DeleteOnTermination": True}}],
               "InstanceMarketOptions": {"MarketType": "spot", "SpotOptions": {
                   "MaxPrice": "2.50", "SpotInstanceType": "one-time", "InstanceInterruptionBehavior": "terminate"}},
               "TagSpecifications": [{"ResourceType": resource, "Tags": [
                   {"Key": "Name", "Value": "cs243-prism-benchmarks"},
                   {"Key": "Project", "Value": "cs243-prism"},
                   {"Key": "Campaign", "Value": "prism-20261112"}]}
                   for resource in ("instance", "volume", "spot-instances-request")]}
    if not manual:
        payload["UserData"] = prefix + bootstrap
    if zone is not None:
        payload["SubnetId"] = regional["subnets"][zone]
    if market == "on-demand":
        payload.pop("InstanceMarketOptions")
        payload["TagSpecifications"] = [t for t in payload["TagSpecifications"]
                                        if t["ResourceType"] != "spot-instances-request"]
    return payload


def prepare(deployment, region, zone, state_path):
    payload = build_payload(deployment, region, zone)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    state_path = Path(state_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(state_path.read_text()) if state_path.exists() else {"attempts": []}
        if state.get("allocated_instance"):
            raise ValueError("Campaign already allocated its one host; automatic relaunch forbidden")
        attempts = state["attempts"]
        pending = attempts[-1] if attempts and attempts[-1]["status"] == "pending_reconciliation" else None
        if pending:
            if (pending["region"], pending["zone"], pending["payload_sha256"]) != (region, zone, digest):
                raise ValueError("Reconcile the pending launch before changing AZ, region, or payload")
            token = pending["client_token"]
        else:
            token = "prism-20261112-" + uuid.uuid4().hex
            attempts.append({"region": region, "zone": zone, "client_token": token,
                             "payload_sha256": digest, "status": "pending_reconciliation"})
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(state_path)
    payload["ClientToken"] = token
    return payload


def record(state_path, token, outcome, instance=None):
    if outcome not in ("allocated", "InsufficientInstanceCapacity", "DryRunOperation"):
        raise ValueError("Ambiguous failures remain pending until explicitly reconciled")
    state_path = Path(state_path)
    with state_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(state_path.read_text())
        attempt = state["attempts"][-1]
        if attempt["client_token"] != token or attempt["status"] != "pending_reconciliation":
            raise ValueError("Outcome does not match the pending attempt")
        if outcome == "allocated":
            if not instance or not instance.startswith("i-"):
                raise ValueError("Actual EC2 instance ID required")
            state["allocated_instance"] = {"region": attempt["region"], "instance_id": instance}
        attempt["status"] = outcome
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(state_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--zone", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = prepare(json.loads(args.deployment.read_text()), args.region, args.zone, args.state)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"region": args.region, "zone": args.zone, "client_token": payload["ClientToken"],
                      "payload": str(args.out), "status": "intent persisted; execute via AWS MCP only"}))


if __name__ == "__main__":
    main()
