variable "aws_region" {
  type    = string
  default = "ap-south-1"
}

variable "project_name" {
  type    = string
  default = "signconnect-ai"
}

variable "instance_type" {
  type        = string
  default     = "t3.large" # Use "g4dn.xlarge" for NVIDIA T4 GPU
  description = "EC2 instance type (t3.large for CPU inference, g4dn.xlarge for GPU)"
}

variable "ssh_allowed_cidr" {
  type        = string
  description = "Your IP in CIDR notation, e.g. 203.0.113.10/32"
}

variable "public_key_path" {
  type    = string
  default = "~/.ssh/id_ed25519.pub"
}

variable "models_bucket_name" {
  type        = string
  description = "Globally unique S3 bucket name for .pth, .task, and DB init dump"
}
