"""Centralized runtime configuration for local, LocalStack, and live AWS modes."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    aws_region: str
    s3_bucket: str
    recipes_table: str
    moments_table: str
    dadi_units_table: str
    state_machine_arn: str
    bedrock_vision_model_id: str
    bedrock_text_model_id: str
    bedrock_guardrail_id: str | None
    bedrock_guardrail_version: str | None
    use_mock_llm: bool
    localstack_endpoint: str | None
    transcribe_vocab_name: str
    whisper_model_size: str = "small"
    whisper_beam_size: int = 3


def load_config() -> AppConfig:
    return AppConfig(
        aws_region=os.environ.get("AWS_REGION", "ap-south-1"),
        s3_bucket=os.environ.get("S3_BUCKET", "andaaz-se-media-local"),
        recipes_table=os.environ.get("RECIPES_TABLE", "AndaazSeRecipes"),
        moments_table=os.environ.get("MOMENTS_TABLE", "AndaazSeMoments"),
        dadi_units_table=os.environ.get("DADI_UNITS_TABLE", "DadiUnits"),
        state_machine_arn=os.environ.get("STATE_MACHINE_ARN", ""),
        bedrock_vision_model_id=os.environ.get(
            "BEDROCK_VISION_MODEL_ID", "apac.amazon.nova-pro-v1:0"
        ),
        bedrock_text_model_id=os.environ.get(
            "BEDROCK_TEXT_MODEL_ID", "apac.amazon.nova-lite-v1:0"
        ),
        bedrock_guardrail_id=os.environ.get("BEDROCK_GUARDRAIL_ID") or None,
        bedrock_guardrail_version=os.environ.get("BEDROCK_GUARDRAIL_VERSION") or None,
        use_mock_llm=os.environ.get("USE_MOCK_LLM", "false").lower() == "true",
        localstack_endpoint=os.environ.get("LOCALSTACK_ENDPOINT") or None,
        transcribe_vocab_name=os.environ.get(
            "TRANSCRIBE_VOCAB_NAME", "andaaz-se-hinglish-vocab"
        ),
        whisper_model_size=os.environ.get("WHISPER_MODEL_SIZE", "small"),
        whisper_beam_size=max(1, int(os.environ.get("WHISPER_BEAM_SIZE", "3"))),
    )
