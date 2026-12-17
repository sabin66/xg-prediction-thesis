variable "instance_type" {
  description = "The type of instance to start"
  type        = string
  default     = "t3.medium"
}

variable "allowed_ip_cidr" {
  description = "My IP address in CIDR format"
  type        = string
}

variable "repo_url" {
  description = "Projects' repository URL"
  type        = string
}

variable "repo_branch" {
  description = "Repo branch"
  type        = string
  default     = "infra"
}