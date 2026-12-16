# GPU Spot setup and quota requests

This project uses **one shared EC2 instance** in `us-east-1`. Spot quotas belong
to the AWS account and Region, so teammates who SSH into that instance do not
need separate quota increases. See [README.md](README.md) for the full Terraform
and SSH setup.

## Quota request log

Snapshot from October 16, 2026 (Eastern time):

| GPU host | AWS quota | Requested vCPUs | Request status | Applied quota |
| --- | --- | ---: | --- | ---: |
| `p4d.24xlarge` (8 A100s) | `L-7212CCBC` — All P Spot Instance Requests | 96 | `CASE_OPENED` at 7:11 PM; case `179219247200776` | 0 |
| `g6.12xlarge` (4 L4s) | `L-3819A6DF` — All G and VT Spot Instance Requests | 48 | `CASE_OPENED` at 7:14 PM; case `179219246000428` | 0 |

**Both requests have already been submitted.** Keep the commands below as a
record; check status before submitting again. Approval and Spot capacity are
separate. A `g6.xlarge` single-L4 host needs only 4 G Spot vCPUs, which the
requested 48 would also cover.

```sh
# A100 host: request 96 P Spot vCPUs for one p4d.24xlarge.
aws service-quotas request-service-quota-increase \
  --region us-east-1 --service-code ec2 \
  --quota-code L-7212CCBC --desired-value 96

# L4 host: request 48 G Spot vCPUs for one g6.12xlarge.
aws service-quotas request-service-quota-increase \
  --region us-east-1 --service-code ec2 \
  --quota-code L-3819A6DF --desired-value 48
```

## Check approval

The requested amount is not usable until the **applied quota** reaches the
needed value. Check both applied quotas with:

```sh
aws service-quotas get-service-quota \
  --region us-east-1 --service-code ec2 --quota-code L-7212CCBC \
  --query 'Quota.Value' --output text

aws service-quotas get-service-quota \
  --region us-east-1 --service-code ec2 --quota-code L-3819A6DF \
  --query 'Quota.Value' --output text
```

To see request status and support case numbers, use the [Service Quotas request
history](https://console.aws.amazon.com/servicequotas/home) in `us-east-1`.

## Dylan's account

Dylan's AWS account (separate IAM user, us-east-1). Quota requests filed
December 6, 2026:

| Quota | Code | Requested | Applied before request |
| --- | --- | ---: | ---: |
| Running On-Demand G and VT instances | `L-DB2E81BA` | 48 | 0 |
| All G and VT Spot Instance Requests | `L-3819A6DF` | 48 | 8 |

Scripts in `dylan/` use AWS CLI directly (no Terraform). Budget cap is $400
with alerts at 50/80/100%. See `dylan/check-quota.sh` for current status.

## After approval

1. Run `./spot-prices.sh` and choose an available, affordable AZ for the GPU
   type you will use. Spot prices can change.
2. Copy `terraform.tfvars.example` to `terraform.tfvars`. Add the three SSH
   public keys, their allowed public IP CIDRs, the chosen AZ, and optionally
   `instance_type = "g6.12xlarge"` for L4. The default is A100 `p4d.24xlarge`.
3. Run `terraform init`, `terraform plan`, and then `terraform apply` from this
   directory. Only the designated Terraform owner should apply or destroy.
4. Share the `terraform output ssh_commands` result with teammates. Run
   `terraform destroy` when the session is finished.
