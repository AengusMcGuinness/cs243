import copy
import json
import os
import subprocess
import time
from decimal import Decimal
from pathlib import Path

import pytest
from botocore.exceptions import ClientError, ReadTimeoutError

from benchmarks.prism.acquire import Launcher, RETRY
from benchmarks.prism.launch_payload import build_payload

ROOT = Path(__file__).resolve().parents[1]


def failure(code):
    return ClientError({"Error": {"Code": code, "Message": code}}, "RunInstances")


class FakeAWS:
    def __init__(self):
        self.launches = []
        self.published = []
        self.actions = []
        self.email_error = False
        self.confirmed = True
        self.instances = []
        self.quota = 48
        self.price = "4.6016"

    def call(self, service, region, operation, **params):
        if operation == "get_caller_identity":
            return {"Account": "060795944533"}
        if operation == "get_subscription_attributes":
            return {"Attributes": {"PendingConfirmation": "false" if self.confirmed else "true",
                    "TopicArn": "topic", "Endpoint": "user@example.com", "Protocol": "email"}}
        if operation == "get_service_quota":
            return {"Quota": {"Value": self.quota}}
        if operation == "describe_spot_price_history":
            return {"SpotPriceHistory": [
                {"AvailabilityZone": region + "a", "SpotPrice": "1.80"},
                {"AvailabilityZone": region + "b", "SpotPrice": "2.51"}]}
        if operation == "run_instances":
            self.launches.append(copy.deepcopy(params))
            action = self.actions.pop(0) if self.actions else {"Instances": [{"InstanceId": "i-new"}]}
            if isinstance(action, Exception):
                raise action
            return action
        if operation == "publish":
            if self.email_error:
                raise ReadTimeoutError(endpoint_url="https://sns.example.com")
            self.published.append(params)
            return {"MessageId": "message-1"}
        raise AssertionError(operation)

    def pages(self, service, region, operation, **params):
        if operation == "describe_instances":
            return [{"Reservations": [{"Instances": self.instances if region == "us-west-2" else []}]}]
        if operation == "describe_spot_instance_requests":
            return [{"SpotInstanceRequests": []}]
        if operation == "get_products":
            product = {"terms": {"OnDemand": {"term": {"priceDimensions": {
                "price": {"unit": "Hrs", "pricePerUnit": {"USD": self.price}}}}}}}
            return [{"PriceList": [json.dumps(product)]}]
        raise AssertionError(operation)


@pytest.fixture
def settings(tmp_path):
    deployment = json.loads((ROOT / "benchmarks/prism/results/deployment.json").read_text())
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(deployment))
    return {"state": str(tmp_path / "state.json"), "deployment": str(path),
            "account_id": "060795944533", "topic_arn": "topic", "subscription_arn": "subscription",
            "email": "user@example.com", "email_failures": True}


def launcher(settings, aws):
    item = Launcher(settings, aws)
    item.candidates = lambda: [(Decimal("4.6016"), "us-west-2", "us-west-2a", "on-demand"),
                               (Decimal("4.6016"), "us-west-2", "us-west-2b", "on-demand")]
    return item


def state(settings):
    return json.loads(Path(settings["state"]).read_text())


def test_capacity_failure_then_success_stops_and_restart_never_launches(settings):
    aws = FakeAWS()
    aws.actions = [failure("InsufficientInstanceCapacity"), {"Instances": [{"InstanceId": "i-one"}]}]
    assert launcher(settings, aws).cycle() == 0
    assert len(aws.launches) == 2 and len(aws.published) == 1
    assert state(settings)["allocated_instance"]["instance_id"] == "i-one"
    assert launcher(settings, aws).cycle() == 0
    assert len(aws.launches) == 2 and len(aws.published) == 1


def test_each_failed_pass_sends_one_email_summarizing_all_attempts(settings):
    aws = FakeAWS()
    for pass_number in (1, 2):
        aws.actions = [failure("InsufficientInstanceCapacity"), failure("VcpuLimitExceeded")]
        assert launcher(settings, aws).run_pass() == RETRY
        assert len(aws.published) == pass_number
        email = aws.published[-1]
        assert "unsuccessful" in email["Subject"]
        assert "us-west-2a: InsufficientInstanceCapacity" in email["Message"]
        assert "us-west-2b: VcpuLimitExceeded" in email["Message"]
        assert "30 minutes" in email["Message"]
    assert "allocated_instance" not in state(settings)
    assert state(settings)["last_poll_email"]["attempt_count"] == 2


def test_successful_pass_sends_only_success_email_then_stops(settings):
    aws = FakeAWS()
    aws.actions = [failure("InsufficientInstanceCapacity"), {"Instances": [{"InstanceId": "i-one"}]}]
    assert launcher(settings, aws).run_pass() == 0
    assert len(aws.published) == 1
    assert "host allocated" in aws.published[0]["Subject"]
    assert launcher(settings, aws).run_pass() == 0
    assert len(aws.launches) == 2 and len(aws.published) == 1


@pytest.mark.parametrize("errors", [
    [failure("InsufficientInstanceCapacity"), failure("InsufficientInstanceCapacity")],
    [ReadTimeoutError(endpoint_url="https://ec2.example.com")],
    [failure("RequestLimitExceeded")],
])
def test_success_only_mode_never_emails_failed_passes(settings, errors):
    settings.pop("email_failures")
    aws = FakeAWS()
    aws.actions = errors
    assert launcher(settings, aws).run_pass() == RETRY
    assert not aws.published


def test_manual_launch_has_no_user_data_and_success_email_describes_manual_setup(settings):
    settings["email_failures"] = False
    path = Path(settings["deployment"])
    deployment = json.loads(path.read_text())
    deployment.update(startup_mode="manual", max_lifetime_hours=None)
    deployment["on_demand_authorization"]["max_lifetime_hours"] = None
    path.write_text(json.dumps(deployment))
    aws = FakeAWS()
    assert launcher(settings, aws).run_pass() == 0
    assert "UserData" not in aws.launches[0]
    assert aws.launches[0]["InstanceInitiatedShutdownBehavior"] == "stop"
    assert len(aws.published) == 1
    assert "No custom startup script" in aws.published[0]["Message"]
    assert "No automatic shutdown" in aws.published[0]["Message"]
    assert "bootstrap starts automatically" not in aws.published[0]["Message"]


def test_switch_to_manual_mode_never_reissues_ambiguous_bootstrap_request(settings):
    aws = FakeAWS()
    aws.actions = [ReadTimeoutError(endpoint_url="https://ec2.example.com")]
    assert launcher(settings, aws).run_pass() == RETRY
    path = Path(settings["deployment"])
    deployment = json.loads(path.read_text())
    deployment["startup_mode"] = "manual"
    path.write_text(json.dumps(deployment))
    with pytest.raises(RuntimeError, match="Pending launch includes a startup script"):
        launcher(settings, aws).cycle()
    assert len(aws.launches) == 1


def test_status_email_failure_does_not_lose_launch_state_or_stop_retries(settings):
    aws = FakeAWS()
    aws.email_error = True
    aws.actions = [failure("InsufficientInstanceCapacity"), failure("InsufficientInstanceCapacity")]
    assert launcher(settings, aws).run_pass() == RETRY
    assert len(state(settings)["attempts"]) == 2
    assert "pending_request" not in state(settings)
    assert "allocated_instance" not in state(settings)


def test_ambiguous_launch_emails_status_without_switching_zones(settings):
    aws = FakeAWS()
    aws.actions = [ReadTimeoutError(endpoint_url="https://ec2.example.com")]
    assert launcher(settings, aws).run_pass() == RETRY
    assert len(aws.launches) == 1 and len(aws.published) == 1
    assert "ReadTimeoutError" in aws.published[0]["Message"]
    assert state(settings)["pending_request"]["payload"] == aws.launches[0]


def test_no_eligible_candidate_emails_status_without_attempting_a_launch(settings):
    aws = FakeAWS()
    aws.quota = 8
    assert Launcher(settings, aws).run_pass() == RETRY
    assert aws.launches == []
    assert "No candidate meets" in aws.published[0]["Message"]


def prior_host(instance_id="i-prior", status="terminated"):
    return {"InstanceId": instance_id, "State": {"Name": status}, "Tags": [
        {"Key": "Project", "Value": "cs243-prism"},
        {"Key": "Campaign", "Value": "prism-20261112"}]}


def test_authorized_replacement_ignores_only_named_terminated_predecessor(settings):
    settings["replacement_for"] = "i-prior"
    aws = FakeAWS()
    aws.instances = [prior_host()]
    assert launcher(settings, aws).cycle() == 0
    assert len(aws.launches) == 1
    assert state(settings)["allocated_instance"]["instance_id"] == "i-new"
    assert {"Key": "ReplacementFor", "Value": "i-prior"} in aws.launches[0]["TagSpecifications"][0]["Tags"]
    assert launcher(settings, aws).cycle() == 0
    assert len(aws.launches) == 1


def test_replacement_cannot_launch_while_predecessor_is_running(settings):
    settings["replacement_for"] = "i-prior"
    aws = FakeAWS()
    aws.instances = [prior_host(status="running")]
    assert launcher(settings, aws).run_pass() == RETRY
    assert not aws.launches


def test_another_terminated_allocation_consumes_replacement_allowance(settings):
    settings["replacement_for"] = "i-prior"
    aws = FakeAWS()
    aws.instances = [prior_host(), prior_host("i-replacement")]
    assert launcher(settings, aws).cycle() == 0
    assert not aws.launches
    assert state(settings)["allocated_instance"]["instance_id"] == "i-replacement"


def test_on_demand_only_never_queries_spot_or_offers_spot(settings):
    settings["on_demand_only"] = True
    class OnDemandAWS(FakeAWS):
        def call(self, service, region, operation, **params):
            assert operation != "describe_spot_price_history"
            assert params.get("QuotaCode") != "L-3819A6DF"
            return super().call(service, region, operation, **params)
    candidates = Launcher(settings, OnDemandAWS()).candidates()
    assert candidates
    assert all(region == "us-west-2" and market == "on-demand"
               for cost, region, zone, market in candidates)


def test_read_only_pass_never_emails(settings):
    aws = FakeAWS()
    assert launcher(settings, aws).run_pass(check=True) == 0
    assert aws.published == aws.launches == []
    assert not Path(settings["state"]).exists()


def test_blocked_reconciliation_keeps_emailing_without_new_launches(settings):
    aws = FakeAWS()
    aws.actions = [ReadTimeoutError(endpoint_url="https://ec2.example.com")]
    assert launcher(settings, aws).run_pass() == RETRY
    saved = state(settings)
    saved["pending_request"]["created"] = time.time() - 7 * 3600
    Path(settings["state"]).write_text(json.dumps(saved))
    assert launcher(settings, aws).run_pass() == RETRY
    assert len(aws.launches) == 1 and len(aws.published) == 2
    assert "reconcile before retrying" in aws.published[-1]["Message"]


def test_lost_launch_response_reuses_exact_request_and_does_not_try_other_zone(settings):
    aws = FakeAWS()
    aws.actions = [ReadTimeoutError(endpoint_url="https://ec2.example.com")]
    with pytest.raises(ReadTimeoutError):
        launcher(settings, aws).cycle()
    assert len(aws.launches) == 1
    saved_request = state(settings)["pending_request"]["payload"]
    assert launcher(settings, aws).cycle() == 0
    assert aws.launches == [saved_request, saved_request]


def test_email_failure_retries_only_notification(settings):
    aws = FakeAWS()
    aws.email_error = True
    with pytest.raises(ReadTimeoutError):
        launcher(settings, aws).cycle()
    assert state(settings)["allocated_instance"]["instance_id"] == "i-new"
    aws.email_error = False
    assert launcher(settings, aws).cycle() == 0
    assert len(aws.launches) == 1 and len(aws.published) == 1


def test_cloud_reconciliation_handles_crash_before_local_success_save(settings):
    aws = FakeAWS()
    aws.actions = [ReadTimeoutError(endpoint_url="https://ec2.example.com")]
    with pytest.raises(ReadTimeoutError):
        launcher(settings, aws).cycle()
    aws.instances = [{"InstanceId": "i-recovered", "State": {"Name": "terminated"},
                     "Tags": [{"Key": "Project", "Value": "cs243-prism"},
                              {"Key": "Campaign", "Value": "prism-20261112"}]}]
    assert launcher(settings, aws).cycle() == 0
    assert state(settings)["allocated_instance"]["instance_id"] == "i-recovered"
    assert len(aws.launches) == 1


def test_pending_request_definitively_rejected_is_cleared(settings):
    aws = FakeAWS()
    aws.actions = [ReadTimeoutError(endpoint_url="https://ec2.example.com")]
    with pytest.raises(ReadTimeoutError):
        launcher(settings, aws).cycle()
    aws.actions = [failure("InsufficientInstanceCapacity")]
    assert launcher(settings, aws).cycle() == RETRY
    assert "pending_request" not in state(settings)
    assert state(settings)["attempts"][-1]["status"] == "InsufficientInstanceCapacity"


def test_expired_ambiguous_request_requires_manual_reconciliation(settings):
    aws = FakeAWS()
    aws.actions = [ReadTimeoutError(endpoint_url="https://ec2.example.com")]
    with pytest.raises(ReadTimeoutError):
        launcher(settings, aws).cycle()
    saved = state(settings)
    saved["pending_request"]["created"] = time.time() - 7 * 3600
    Path(settings["state"]).write_text(json.dumps(saved))
    with pytest.raises(RuntimeError, match="six hours"):
        launcher(settings, aws).cycle()
    assert len(aws.launches) == 1


def test_budget_and_quota_filters(settings):
    aws = FakeAWS()
    item = Launcher(settings, aws)
    choices = item.candidates()
    assert {c[1] for c in choices if c[3] == "on-demand"} == {"us-west-2"}
    assert all(c[0] <= Decimal("2.50") for c in choices if c[3] == "spot")
    aws.price = "4.61"
    assert all(c[3] == "spot" for c in item.candidates())
    aws.quota = 8
    assert item.candidates() == []


def test_unconfirmed_email_prevents_spend_and_check_is_read_only(settings):
    aws = FakeAWS()
    aws.confirmed = False
    with pytest.raises(RuntimeError, match="Confirm"):
        launcher(settings, aws).cycle()
    assert aws.launches == []
    aws.confirmed = True
    assert launcher(settings, aws).cycle(check=True) == 0
    assert aws.launches == aws.published == []
    assert not Path(settings["state"]).exists()


def test_existing_unrelated_four_gpu_host_blocks_spend(settings):
    aws = FakeAWS()
    aws.instances = [{"InstanceId": "i-other", "State": {"Name": "running"}, "Tags": []}]
    assert launcher(settings, aws).cycle() == RETRY
    assert aws.launches == []


def test_payload_preserves_shutdown_security_and_one_host(settings):
    deployment = json.loads(Path(settings["deployment"]).read_text())
    request = build_payload(deployment, "us-west-2", None, "on-demand")
    assert request["MinCount"] == request["MaxCount"] == 1
    assert request["InstanceType"] == "g6.12xlarge"
    assert request["InstanceInitiatedShutdownBehavior"] == "terminate"
    assert "--on-boot=4h /sbin/poweroff" in request["UserData"]
    assert request["MetadataOptions"]["HttpTokens"] == "required"
    assert "SubnetId" not in request and "InstanceMarketOptions" not in request
    assert {t["ResourceType"] for t in request["TagSpecifications"]} == {"instance", "volume"}
    with pytest.raises(ValueError, match="approved Oregon"):
        build_payload(deployment, "us-east-1", None, "on-demand")
    deployment["on_demand_authorization"]["hourly_usd"] = "5.00"
    with pytest.raises(ValueError, match="approved Oregon"):
        build_payload(deployment, "us-west-2", None, "on-demand")


def test_bash_loop_exits_after_success_without_further_attempts(tmp_path):
    counter = tmp_path / "calls"
    runner = tmp_path / "fake-python"
    runner.write_text(f'#!/bin/sh\nif test -f "{counter}"; then echo success >> "{counter}"; exit 0; fi\necho retry > "{counter}"\nexit 75\n')
    runner.chmod(0o755)
    sleeper = tmp_path / "sleep"
    sleeper.write_text(f'#!/bin/sh\necho "$1" > "{tmp_path / "slept"}"\n')
    sleeper.chmod(0o755)
    env = {**os.environ, "PRISM_LAUNCHER_PYTHON": str(runner), "PATH": str(tmp_path) + ":" + os.environ["PATH"]}
    result = subprocess.run(["bash", str(ROOT / "benchmarks/prism/launch_when_available.sh")], env=env, timeout=5)
    assert result.returncode == 0
    assert counter.read_text().splitlines() == ["retry", "success"]
    assert 1 <= int((tmp_path / "slept").read_text()) <= 60
