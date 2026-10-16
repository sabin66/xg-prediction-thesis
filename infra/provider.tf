terraform {
  required_version = "~> 1.2"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.68"
    }
  }
}

provider "aws" {
  region  = "eu-north-1"
  profile = "xg-dev"
  default_tags {
    tags = {
      Project   = "xg-prediction"
      ManagedBy = "terraform"
    }
  }
}