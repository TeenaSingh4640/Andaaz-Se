"""Bootstrap LocalStack S3 bucket and DynamoDB tables for local integration testing."""

from __future__ import annotations

from backend.shared.aws_clients import make_boto_client
from backend.shared.config import AppConfig, load_config


def bootstrap_localstack(config: AppConfig | None = None) -> None:
    cfg = config or load_config()
    s3 = make_boto_client("s3", cfg)
    ddb = make_boto_client("dynamodb", cfg)

    buckets = [b["Name"] for b in s3.list_buckets().get("Buckets", [])]
    if cfg.s3_bucket not in buckets:
        create_kwargs = {"Bucket": cfg.s3_bucket}
        if cfg.aws_region != "us-east-1":
            create_kwargs["CreateBucketConfiguration"] = {"LocationConstraint": cfg.aws_region}
        s3.create_bucket(**create_kwargs)

    existing_tables = set(ddb.list_tables().get("TableNames", []))

    if cfg.recipes_table not in existing_tables:
        ddb.create_table(
            TableName=cfg.recipes_table,
            BillingMode="PAY_PER_REQUEST",
            AttributeDefinitions=[{"AttributeName": "recipe_id", "AttributeType": "S"}],
            KeySchema=[{"AttributeName": "recipe_id", "KeyType": "HASH"}],
        )

    if cfg.moments_table not in existing_tables:
        ddb.create_table(
            TableName=cfg.moments_table,
            BillingMode="PAY_PER_REQUEST",
            AttributeDefinitions=[
                {"AttributeName": "recipe_id", "AttributeType": "S"},
                {"AttributeName": "moment_id", "AttributeType": "S"},
            ],
            KeySchema=[
                {"AttributeName": "recipe_id", "KeyType": "HASH"},
                {"AttributeName": "moment_id", "KeyType": "RANGE"},
            ],
        )

    if cfg.dadi_units_table not in existing_tables:
        ddb.create_table(
            TableName=cfg.dadi_units_table,
            BillingMode="PAY_PER_REQUEST",
            AttributeDefinitions=[
                {"AttributeName": "family_id", "AttributeType": "S"},
                {"AttributeName": "unit_name", "AttributeType": "S"},
            ],
            KeySchema=[
                {"AttributeName": "family_id", "KeyType": "HASH"},
                {"AttributeName": "unit_name", "KeyType": "RANGE"},
            ],
        )


if __name__ == "__main__":
    bootstrap_localstack()
    print("LocalStack resources bootstrapped.")
