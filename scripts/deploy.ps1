# PriceGym End-to-End AWS Serverless Deployment Script
# Prerequisites: aws configure (logged in), Docker Desktop running, Terraform & Node.js installed
$ErrorActionPreference = "Stop"

$Region = "us-east-2"
$RootDir = Split-Path -Parent $PSScriptRoot
$InfraDir = Join-Path $RootDir "infra"
$FrontendDir = Join-Path $RootDir "frontend"
$OnnxPath = Join-Path $RootDir "artifacts\models\policy.onnx"

if (-not (Test-Path $OnnxPath)) {
    throw "Missing $OnnxPath. Run 'python scripts/export_onnx.py' first."
}

# 1. Bootstrap ECR repository first (solves Lambda <-> ECR chicken-and-egg)
Write-Host "[1/6] Bootstrapping ECR repository..." -ForegroundColor Cyan
Push-Location $InfraDir
terraform init
terraform apply -auto-approve "-target=aws_ecr_repository.lambda" "-target=aws_ecr_lifecycle_policy.lambda_cleanup"
$EcrUrl = (terraform output -raw ecr_repository_url).Trim()
Pop-Location

# 2. Authenticate Docker to ECR, build slim Lambda image, and push
Write-Host "[2/6] Building and pushing Docker Lambda image to $EcrUrl..." -ForegroundColor Cyan
$EcrRegistry = $EcrUrl.Split("/")[0]
aws ecr get-login-password --region $Region | docker login --username AWS --password-stdin $EcrRegistry
Push-Location $RootDir
docker build --provenance=false -f Dockerfile.lambda -t "${EcrUrl}:latest" .
docker push "${EcrUrl}:latest"
Pop-Location

# 3. Apply full Terraform stack (Lambda, API Gateway, DynamoDB, S3, CloudFront, EventBridge)
Write-Host "[3/6] Applying full Terraform infrastructure..." -ForegroundColor Cyan
Push-Location $InfraDir
terraform apply -auto-approve
$ModelsBucket = (terraform output -raw s3_models_bucket).Trim()
$FrontendBucket = (terraform output -raw s3_frontend_bucket).Trim()
$ApiUrl = (terraform output -raw api_gateway_url).Trim()
$CloudFrontId = (terraform output -raw cloudfront_distribution_id).Trim()
$CloudFrontUrl = (terraform output -raw cloudfront_url).Trim()
Pop-Location

# 4. Upload ONNX policy to S3 Model Registry
Write-Host "[4/6] Uploading policy.onnx to s3://$ModelsBucket/models/v1/policy.onnx..." -ForegroundColor Cyan
aws s3 cp $OnnxPath "s3://$ModelsBucket/models/v1/policy.onnx" --region $Region

# 5. Wait for Lambda functions to become active and refresh with latest ECR image
Write-Host "[5/6] Waiting for Lambda functions and refreshing latest ECR image..." -ForegroundColor Cyan
aws lambda wait function-active-v2 --function-name pricegym-api --region $Region
aws lambda wait function-active-v2 --function-name pricegym-repricer --region $Region
aws lambda update-function-code --function-name pricegym-api --image-uri "${EcrUrl}:latest" --region $Region | Out-Null
aws lambda update-function-code --function-name pricegym-repricer --image-uri "${EcrUrl}:latest" --region $Region | Out-Null

# 6. Build React dashboard pointing at API Gateway & deploy to S3 + CloudFront
Write-Host "[6/6] Building and deploying React frontend to CloudFront..." -ForegroundColor Cyan
Push-Location $FrontendDir
$env:VITE_API_BASE_URL = $ApiUrl
npm.cmd ci
npm.cmd run build
aws s3 sync dist/ "s3://$FrontendBucket/" --delete --region $Region
aws cloudfront create-invalidation --distribution-id $CloudFrontId --paths "/*" | Out-Null
Pop-Location

Write-Host "`nDeployment complete!" -ForegroundColor Green
Write-Host "  Dashboard (CloudFront): $CloudFrontUrl"
Write-Host "  API Gateway Endpoint:   $ApiUrl"