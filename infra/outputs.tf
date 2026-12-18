output "s3_bucket_id" {
  description = "S3 Bucket ID"
  value       = aws_s3_bucket.weights.bucket
}

output "instance_id" {
  description = "EC2 Instance ID"
  value       = aws_instance.app.id
}

output "app_url" {
  description = "Application URL"
  value       = "http://${aws_instance.app.public_dns}:8501"
}