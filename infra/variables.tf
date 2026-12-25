variable "aws_region" {
  description = "AWS region for all PriceGym resources"
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Resource name prefix"
  type        = string
  default     = "pricegym"
}

variable "image_tag" {
  description = "Docker image tag in ECR to deploy to Lambda"
  type        = string
  default     = "latest"
}

variable "s3_model_key" {
  description = "S3 object key for the exported ONNX policy"
  type        = string
  default     = "models/v1/policy.onnx"
}