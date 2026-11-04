variable "region" {
  description = "AWS Region for the shared benchmark host."
  type        = string
  default     = "us-east-1"
}

variable "instance_type" {
  description = "p4d.24xlarge has eight A100 GPUs. g6.12xlarge has four L4 GPUs for cheaper development."
  type        = string
  default     = "p4d.24xlarge"
}

variable "availability_zone" {
  description = "Required AZ for the instance. Check live Spot prices immediately before choosing; capacity can still be unavailable."
  type        = string

  validation {
    condition     = can(regex("^[a-z]{2}-[a-z]+-[0-9]+[a-z]$", var.availability_zone))
    error_message = "Use a standard AWS availability zone such as us-east-1b."
  }
}

variable "ssh_users" {
  description = "One to three Unix usernames mapped to their individual SSH public keys."
  type        = map(string)

  validation {
    condition = length(var.ssh_users) >= 1 && length(var.ssh_users) <= 3 && alltrue([
      for name, key in var.ssh_users :
      can(regex("^[a-z_][a-z0-9_-]{0,30}$", name)) &&
      can(regex("^(ssh-ed25519|ecdsa-sha2-nistp256|ssh-rsa) [A-Za-z0-9+/]+={0,2}( .*)?$", trimspace(key)))
    ])
    error_message = "Supply one to three safe Unix usernames, each with a valid SSH public key."
  }
}

variable "ssh_ingress_cidrs" {
  description = "Public /32 IP addresses or narrow CIDRs from which the three users may SSH."
  type        = list(string)

  validation {
    condition     = length(var.ssh_ingress_cidrs) > 0 && alltrue([for cidr in var.ssh_ingress_cidrs : can(cidrnetmask(cidr)) && cidr != "0.0.0.0/0"])
    error_message = "Supply at least one valid IPv4 CIDR; 0.0.0.0/0 is not allowed."
  }
}

variable "spot_max_price" {
  description = "Optional maximum Spot price in USD per instance-hour. Check current pricing before setting it."
  type        = string
  default     = null
  nullable    = true
}

variable "root_volume_gb" {
  description = "Encrypted gp3 root volume size in GiB. Deleted with the Spot instance."
  type        = number
  default     = 200

  validation {
    condition     = var.root_volume_gb >= 100 && var.root_volume_gb <= 1000
    error_message = "root_volume_gb must be between 100 and 1000 GiB."
  }
}
