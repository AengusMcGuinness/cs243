import datetime
import json

import pytest
from botocore.exceptions import ClientError, ReadTimeoutError

from benchmarks.prism.acquire import RETRY
from benchmarks.prism.resume import Resumer
from test_prism_acquire import FakeAWS, settings, state


class ResumeAWS(FakeAWS):
    def __init__(self, target):
        super().__init__()
        self.target = target
        self.status = "stopped"
        self.starts = []
        self.start_error = None
        self.guard_enabled = True

    def call(self, service, region, operation, **params):
        if operation == "get_schedule":
            return {"State": "ENABLED" if self.guard_enabled else "DISABLED",
                    "ScheduleExpression": "at(" + self.target["deadline_utc"].removesuffix("Z") + ")",
                    "ScheduleExpressionTimezone": "UTC", "FlexibleTimeWindow": {"Mode": "OFF"},
                    "Target": {"Arn": "arn:aws:scheduler:::aws-sdk:ec2:stopInstances",
                               "RoleArn": self.target["schedule_role_arn"],
                               "Input": json.dumps({"InstanceIds": [self.target["instance_id"]]})}}
        if operation == "describe_instances":
            return {"Reservations": [{"Instances": [{"InstanceId": self.target["instance_id"],
                    "InstanceType": "g6.12xlarge", "State": {"Name": self.status}}]}]}
        if operation == "start_instances":
            self.starts.append(params)
            if self.start_error:
                raise self.start_error
            self.status = "pending"
            return {"StartingInstances": []}
        return super().call(service, region, operation, **params)


@pytest.fixture
def resumed(settings):
    deadline = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1)
    settings["resume_existing"] = {"instance_id": "i-retained", "region": "us-west-2",
        "deadline_utc": deadline.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schedule_name": "stop", "schedule_group": "budget", "schedule_role_arn": "role"}
    return settings, ResumeAWS(settings["resume_existing"])


def test_capacity_retries_then_running_emails_once_and_never_launches(resumed):
    config, aws = resumed
    aws.start_error = ClientError({"Error": {"Code": "InsufficientInstanceCapacity"}}, "StartInstances")
    assert Resumer(config, aws).cycle() == RETRY
    assert not aws.published and not state(config).get("start_intent")
    aws.start_error = None
    assert Resumer(config, aws).cycle() == RETRY
    assert Resumer(config, aws).cycle() == RETRY
    assert len(aws.starts) == 2 and not aws.published
    aws.status = "running"
    assert Resumer(config, aws).cycle() == 0
    assert Resumer(config, aws).cycle() == 0
    assert len(aws.published) == 1 and not aws.launches
    assert "did not start any benchmark" in aws.published[0]["Message"]
    assert "automatic stop deadline" in aws.published[0]["Message"]


def test_missing_guard_or_expired_window_prevents_start(resumed):
    config, aws = resumed
    aws.guard_enabled = False
    with pytest.raises(ValueError, match="External stop schedule"):
        Resumer(config, aws).cycle()
    aws.guard_enabled = True
    config["resume_existing"]["deadline_utc"] = "2020-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="Budget window expired"):
        Resumer(config, aws).cycle()
    assert not aws.starts and not aws.published


def test_ambiguous_start_stopped_requires_reconciliation(resumed):
    config, aws = resumed
    aws.start_error = ReadTimeoutError(endpoint_url="https://ec2.example.com")
    with pytest.raises(ReadTimeoutError):
        Resumer(config, aws).cycle()
    with pytest.raises(ValueError, match="unconfirmed start"):
        Resumer(config, aws).cycle()
    assert len(aws.starts) == 1 and not aws.published
    aws.status = "running"
    assert Resumer(config, aws).cycle() == 0
    assert len(aws.starts) == 1 and len(aws.published) == 1


def test_email_failure_never_restarts_host(resumed):
    config, aws = resumed
    assert Resumer(config, aws).cycle() == RETRY
    aws.status = "running"
    aws.email_error = True
    with pytest.raises(ReadTimeoutError):
        Resumer(config, aws).cycle()
    aws.email_error = False
    assert Resumer(config, aws).cycle() == 0
    assert len(aws.starts) == 1 and len(aws.published) == 1


def test_user_stop_after_accepted_start_is_not_undone(resumed):
    config, aws = resumed
    assert Resumer(config, aws).cycle() == RETRY
    aws.status = "stopped"
    with pytest.raises(ValueError, match="after an accepted"):
        Resumer(config, aws).cycle()
    assert len(aws.starts) == 1


def test_read_only_check_has_no_mutations(resumed):
    config, aws = resumed
    assert Resumer(config, aws).cycle(check=True) == 0
    assert not aws.starts and not aws.launches and not aws.published
