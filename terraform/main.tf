terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = var.region
}

data "aws_ssm_parameter" "gpu_ami" {
  name = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id"
}

data "aws_ec2_instance_type_offerings" "gpu" {
  filter {
    name   = "instance-type"
    values = [var.instance_type]
  }

  location_type = "availability-zone"
}

data "aws_ec2_spot_price" "selected" {
  instance_type     = var.instance_type
  availability_zone = var.availability_zone

  filter {
    name   = "product-description"
    values = ["Linux/UNIX"]
  }
}

locals {
  cloud_config = {
    groups = ["cs243"]
    users = concat(
      ["default"],
      [for name, key in var.ssh_users : {
        name                = name
        groups              = ["cs243"]
        shell               = "/bin/bash"
        lock_passwd         = true
        sudo                = "ALL=(ALL) NOPASSWD:ALL"
        ssh_authorized_keys = [key]
      }]
    )
    ssh_pwauth = false
    runcmd = [
      ["mkdir", "-p", "/srv/cs243"],
      ["chgrp", "cs243", "/srv/cs243"],
      ["chmod", "2775", "/srv/cs243"],
    ]
  }
}

resource "aws_vpc" "project" {
  cidr_block           = "10.243.0.0/16"
  enable_dns_hostnames = true

  tags = { Name = "cs243" }
}

resource "aws_subnet" "public" {
  vpc_id                  = aws_vpc.project.id
  cidr_block              = "10.243.1.0/24"
  availability_zone       = var.availability_zone
  map_public_ip_on_launch = true

  tags = { Name = "cs243-public" }
}

resource "aws_internet_gateway" "project" {
  vpc_id = aws_vpc.project.id
  tags   = { Name = "cs243" }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.project.id

  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.project.id
  }

  tags = { Name = "cs243-public" }
}

resource "aws_route_table_association" "public" {
  subnet_id      = aws_subnet.public.id
  route_table_id = aws_route_table.public.id
}

resource "aws_security_group" "ssh" {
  name_prefix = "cs243-ssh-"
  description = "SSH from the three approved networks"
  vpc_id      = aws_vpc.project.id

  ingress {
    description = "SSH"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = var.ssh_ingress_cidrs
  }

  egress {
    description = "Outbound access for packages and model downloads"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Name = "cs243-ssh" }
}

resource "aws_instance" "benchmark" {
  ami                         = data.aws_ssm_parameter.gpu_ami.value
  instance_type               = var.instance_type
  availability_zone           = var.availability_zone
  subnet_id                   = aws_subnet.public.id
  vpc_security_group_ids      = [aws_security_group.ssh.id]
  associate_public_ip_address = true
  user_data                   = "#cloud-config\n${yamlencode(local.cloud_config)}"
  user_data_replace_on_change = true

  instance_market_options {
    market_type = "spot"
    spot_options {
      spot_instance_type             = "one-time"
      instance_interruption_behavior = "terminate"
      max_price                      = var.spot_max_price
    }
  }

  root_block_device {
    volume_size           = var.root_volume_gb
    volume_type           = "gp3"
    encrypted             = true
    delete_on_termination = true
  }

  metadata_options {
    http_tokens   = "required"
    http_endpoint = "enabled"
  }

  tags = {
    Name    = "cs243-benchmark"
    Project = "cs243"
  }

  lifecycle {
    ignore_changes = [ami]

    precondition {
      condition     = contains(data.aws_ec2_instance_type_offerings.gpu.locations, var.availability_zone)
      error_message = "The selected instance type is not offered in the chosen availability zone."
    }
  }
}

output "instance_id" {
  value = aws_instance.benchmark.id
}

output "public_ip" {
  value = aws_instance.benchmark.public_ip
}

output "availability_zone" {
  value = var.availability_zone
}

output "current_spot_price_usd_per_hour" {
  description = "Latest published Linux/UNIX Spot price in the selected AZ; not a capacity guarantee."
  value       = data.aws_ec2_spot_price.selected.spot_price
}

output "ssh_commands" {
  value = { for name in keys(var.ssh_users) : name => "ssh ${name}@${aws_instance.benchmark.public_ip}" }
}
