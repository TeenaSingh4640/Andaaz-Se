"""Boto3 client factory supporting Live AWS and LocalStack endpoints."""

from __future__ import annotations

from typing import Any

import boto3
from botocore.config import Config

from backend.shared.config import AppConfig, load_config


def make_boto_client(service_name: str, config: AppConfig | None = None) -> Any:
    cfg = config or load_config()
    kwargs: dict[str, Any] = {"region_name": cfg.aws_region}
    # Bedrock and Transcribe are always AWS-hosted (LocalStack CE does not emulate them)
    if cfg.localstack_endpoint and service_name in {"s3", "dynamodb", "stepfunctions", "sts"}:
        kwargs["endpoint_url"] = cfg.localstack_endpoint
        kwargs.setdefault("aws_access_key_id", "test")
        kwargs.setdefault("aws_secret_access_key", "test")
    elif service_name == "s3":
        # Force regional S3 endpoint + SigV4 so browser presigned PUTs never hit a 307 global redirect
        kwargs["endpoint_url"] = f"https://s3.{cfg.aws_region}.amazonaws.com"
        kwargs["config"] = Config(signature_version="s3v4")
    return boto3.client(service_name, **kwargs)


def make_dynamodb_resource(config: AppConfig | None = None) -> Any:
    cfg = config or load_config()
    kwargs: dict[str, Any] = {"region_name": cfg.aws_region}
    if cfg.localstack_endpoint:
        kwargs["endpoint_url"] = cfg.localstack_endpoint
        kwargs.setdefault("aws_access_key_id", "test")
        kwargs.setdefault("aws_secret_access_key", "test")
    return boto3.resource("dynamodb", **kwargs)
