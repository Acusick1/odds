# The collector VM and everything that goes with it. scripts/collector.py creates and destroys
# this whole directory; nothing here holds data that must survive.
terraform {
  required_version = ">= 1.10"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }

  backend "s3" {
    bucket       = "odds-scheduler-terraform-state"
    key          = "collector/vm/terraform.tfstate"
    region       = "eu-west-1"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = "eu-west-2"

  default_tags {
    tags = {
      Project   = "odds-collector"
      ManagedBy = "terraform"
    }
  }
}

data "aws_caller_identity" "current" {}

data "aws_region" "current" {}

data "aws_vpc" "default" {
  default = true
}

# The standard Amazon Linux image has the SSM agent and the AWS CLI installed.
data "aws_ssm_parameter" "ami" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

locals {
  account     = data.aws_caller_identity.current.account_id
  dump_bucket = "odds-collector-dumps-${local.account}"
}

resource "aws_iam_role" "collector" {
  name = "odds-collector"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

# Written out rather than attaching AmazonSSMManagedInstanceCore, which lets the VM read every
# parameter in the account.
resource "aws_iam_role_policy" "collector" {
  name = "odds-collector"
  role = aws_iam_role.collector.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "SessionManager"
        Effect = "Allow"
        Action = [
          "ssm:UpdateInstanceInformation",
          "ssmmessages:CreateControlChannel",
          "ssmmessages:CreateDataChannel",
          "ssmmessages:OpenControlChannel",
          "ssmmessages:OpenDataChannel",
          "ec2messages:AcknowledgeMessage",
          "ec2messages:DeleteMessage",
          "ec2messages:FailMessage",
          "ec2messages:GetEndpoint",
          "ec2messages:GetMessages",
          "ec2messages:SendReply",
        ]
        Resource = "*"
      },
      {
        Sid      = "OwnSecrets"
        Effect   = "Allow"
        Action   = "ssm:GetParameter"
        Resource = "arn:aws:ssm:${data.aws_region.current.name}:${local.account}:parameter/odds-collector/*"
      },
      {
        Sid      = "Dumps"
        Effect   = "Allow"
        Action   = ["s3:PutObject", "s3:GetObject"]
        Resource = "arn:aws:s3:::${local.dump_bucket}/dumps/*"
      },
      {
        Sid      = "UsageHistory"
        Effect   = "Allow"
        Action   = "s3:PutObject"
        Resource = "arn:aws:s3:::${local.dump_bucket}/usage/*"
      },
    ]
  })
}

resource "aws_iam_instance_profile" "collector" {
  name = "odds-collector"
  role = aws_iam_role.collector.name
}

resource "aws_security_group" "collector" {
  name        = "odds-collector"
  description = "Outbound only; shell access is through Session Manager"
  vpc_id      = data.aws_vpc.default.id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "collector" {
  ami                    = data.aws_ssm_parameter.ami.value
  instance_type          = "t3a.small"
  iam_instance_profile   = aws_iam_instance_profile.collector.name
  vpc_security_group_ids = [aws_security_group.collector.id]

  metadata_options {
    http_endpoint = "enabled"
    http_tokens   = "required"
    # Containers are one hop further away, so they cannot read the VM's credentials.
    http_put_response_hop_limit = 1
  }

  root_block_device {
    volume_type = "gp3"
    volume_size = 30
    encrypted   = true
  }

  tags = {
    Name = "odds-collector"
  }

  lifecycle {
    # A newer image would replace the VM and lose its database.
    ignore_changes = [ami]
  }

  # Setup uploads a dump and reads the secrets, so the policy must exist first.
  depends_on = [aws_iam_role_policy.collector]
}
