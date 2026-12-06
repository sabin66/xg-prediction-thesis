resource "aws_security_group" "app" {
  name        = "xg-prediction-app"
  vpc_id      = data.aws_vpc.default.id
  description = "Firewall for the xg-prediction app server"
  tags = {
    Name = "xg-prediction-app"
  }
}

resource "aws_vpc_security_group_ingress_rule" "app_streamlit" {
  security_group_id = aws_security_group.app.id
  description       = "Streamlit frontend from the allowed IP only"
  cidr_ipv4         = var.allowed_ip_cidr
  from_port         = 8501
  ip_protocol       = "tcp"
  to_port           = 8501
}

resource "aws_vpc_security_group_egress_rule" "app_all_outbound" {
  security_group_id = aws_security_group.app.id
  description       = "All outbound: apt, GitHub, PyPI, Docker Hub, S3"
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "-1"
}
