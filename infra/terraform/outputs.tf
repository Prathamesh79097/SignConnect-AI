output "public_ip" {
  value = aws_eip.app_ip.public_ip
}

output "models_s3_bucket" {
  value = aws_s3_bucket.models.bucket
}
