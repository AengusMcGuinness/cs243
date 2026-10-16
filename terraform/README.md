# Shared EC2 benchmark host

This Terraform configuration creates one Spot GPU host in `us-east-1` for three
students. Each student has a separate Linux account and SSH public key. The
security group permits SSH only from the CIDRs you supply. It creates a new
public VPC/subnet, a 200 GiB encrypted gp3 root volume, and uses the current
AWS Deep Learning Base GPU AMI for Ubuntu 24.04. No resources are created until
you run `terraform apply`.

## Choose the GPU

- `p4d.24xlarge` (default): eight 40 GB A100 GPUs. This is the smallest AWS EC2
  instance type with A100 GPUs, so use GPUs 0 and 1 for the two-GPU experiment.
- `g6.12xlarge`: four 24 GB L4 GPUs. This is a lower-cost option for developing
  the same single-host software, but performance results cannot be presented as
  A100 results.
- `g6.xlarge`: one 24 GB L4 GPU, useful for setup and single-GPU smoke tests.

Spot prices and capacity vary by AZ and time. With working AWS credentials,
`./spot-prices.sh` shows recent prices for these types. The EC2 console's Spot
pricing history is another source. Check quota for the selected GPU family and
Spot capacity before applying. The first supported AZ is selected unless
`availability_zone` is set; an offering does not guarantee Spot capacity.

## Set up

1. Give all three students access to the AWS account and this private GitHub
   repository as appropriate. Choose who will own the Terraform state: only one
   person should run `terraform apply` or `terraform destroy` from one checkout.
2. Each student creates an SSH key if needed: `ssh-keygen -t ed25519`. Collect
   **public** key lines from `~/.ssh/id_ed25519.pub`, never private keys.
3. Copy `terraform.tfvars.example` to `terraform.tfvars`. Replace the three
   usernames, public keys, and public IP `/32` CIDRs. This file is Git-ignored.
4. From this directory, run:

   ```sh
   terraform init
   terraform plan
   terraform apply
   terraform output ssh_commands
   ```

After boot, wait for cloud-init to finish before logging in. Each user can
connect with their own private key and has passwordless sudo. `/srv/cs243` is a
shared group directory. Install the project code and Python environment there
after SSH login. The AMI includes NVIDIA drivers; verify with `nvidia-smi`.
Private GitHub repository access and Meta Llama model access must be configured
separately on the host. Do not place GitHub or Hugging Face tokens in Terraform
variables, state, or user data.

Keep model and benchmark setup identical across the three systems. Pin model
revisions, use the same GPU IDs, workload, precision, context length, and
concurrency, and run each system separately to avoid contention.

## Costs and cleanup

Spot can be interrupted with about two minutes' warning, and this setup
terminates on interruption. The root disk is deleted on termination, so save
benchmark outputs outside the instance after each run. The host, EBS volume,
and public IPv4 address incur charges; `terraform destroy` removes them when
finished. A Spot price cap is optional (`spot_max_price`), but a cap below the
current price can prevent launch. Do not leave the instance running between
sessions.
