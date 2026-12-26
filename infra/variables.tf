variable "instance_type" {
  description = "The type of instance to start"
  type        = string
  default     = "m7i-flex.large"
}

variable "repo_url" {
  description = "Projects' repository URL"
  type        = string
}

variable "repo_branch" {
  description = "Repo branch"
  type        = string
  default     = "main"
}

variable "budget_limit" {
  description = "Budget limit in USD"
  type        = number
  default     = 30
}

variable "budget_email" {
  description = "Email address to send budget alerts to"
  type        = string
}