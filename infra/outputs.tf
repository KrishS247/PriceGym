output "cloudfront_url" {
  value = "https://${aws_cloudfront_distribution.frontend.domain_name}"
}

output "cloudfront_distribution_id" {
  value = aws_cloudfront_distribution.frontend.id
}

output "api_gateway_url" {
  value = aws_apigatewayv2_api.http_api.api_endpoint
}

output "ecr_repository_url" {
  value = aws_ecr_repository.lambda.repository_url
}

output "s3_models_bucket" {
  value = aws_s3_bucket.models.bucket
}

output "s3_frontend_bucket" {
  value = aws_s3_bucket.frontend.bucket
}