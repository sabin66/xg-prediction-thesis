resource "aws_instance" "app" {
  ami             = data.aws_ami.ubuntu.id
  instance_type   = var.instance_type
  subnet_id       = data.aws_subnets.subnets[0]
  vpc_security_group_ids = aws_security_group.app

  tags = {
    Name = "xg-prediction-app"
  }

  associate_public_ip_address = true
  iam_instance_profile        = aws_iam_instance_profile.app.name
  user_data_replace_on_change = true

  metadata_options {
    http_tokens = "required"
  }

  root_block_device {
    encrypted   = true
    volume_size = 30
    volume_type = "gp3"
  }
  #i dont get the ignore_changes on the AMI
  #user_data in part B
}