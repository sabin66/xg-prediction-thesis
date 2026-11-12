terraform {
  required_version = "~> 1.11"

  backend "s3" {
    bucket       = "xg-prediction-tfstate-1086"
    key          = "xg-prediction/main.tfstate"
    region       = "eu-north-1"
    profile      = "xg-dev-tf"
    use_lockfile = true
    encrypt      = true
  }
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