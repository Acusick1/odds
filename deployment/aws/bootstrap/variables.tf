variable "aws_region" {
  description = "AWS region of the buckets"
  type        = string
  default     = "eu-west-1"
}

variable "state_bucket_name" {
  description = "Name of the S3 bucket for Terraform state storage"
  type        = string
  default     = "odds-scheduler-terraform-state"
}

variable "model_bucket_name" {
  description = "S3 bucket name for trained model artifacts"
  type        = string
  default     = "odds-models-685946576110"
}
