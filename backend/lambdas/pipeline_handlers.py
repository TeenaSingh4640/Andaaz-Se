"""Step Functions handlers for Vision Read (Map), Human Wait Token, Recipe Gen, and Publish."""

from __future__ import annotations

import json
from typing import Any

from backend.agents.recipe_agent import RecipeWriterAgent
from backend.shared.aws_clients import make_boto_client
from backend.shared.calibration import resolve_calibrated_quantity
from backend.shared.classifier import classify_recipe
from backend.shared.config import load_config
from backend.shared.schemas import (
    AnchorWeight,
    DadiUnit,
    DetectedMoment,
    HumanConfirmation,
    MomentGateResult,
    ReferenceObject,
    VerifiedMoment,
    VisionMomentAnalysis,
)
from backend.shared.store import RecipeStore, get_store


def vision_read_handler(
    event: dict[str, Any],
    context: Any = None,
    store: RecipeStore | None = None,
) -> dict[str, Any]:
    """Step Functions Distributed Map item handler (parallel per-moment CV + Bedrock Nova Pro)."""
    from backend.agents.vision_agent import CulinaryInsightAgent
    from backend.cv.pipeline import run_cv_pipeline_on_frames

    cfg = load_config()
    active_store = get_store(store)
    recipe_id = event["recipe_id"]
    moment = DetectedMoment.model_validate(event["moment"])

    recipe = active_store.get_recipe(recipe_id) or {}
    family_id = recipe.get("owner_id", "default_family")
    reference_obj = recipe.get("reference_object")
    anchor_weights = recipe.get("anchor_weights", [])
    dadi_units = active_store.get_dadi_units(family_id)

    frames_bytes: list[bytes] = []
    if not cfg.use_mock_llm or moment.keyframe_keys:
        try:
            s3 = make_boto_client("s3", cfg)
            for key in moment.keyframe_keys[:10]:
                obj = s3.get_object(Bucket=cfg.s3_bucket, Key=key)
                frames_bytes.append(obj["Body"].read())
        except Exception:
            if not cfg.use_mock_llm:
                raise
    if not frames_bytes:
        frames_bytes = [b"mock_frame_0", b"mock_frame_1", b"mock_frame_2", b"mock_frame_3"]

    cv_tel = run_cv_pipeline_on_frames(
        frames_bytes=frames_bytes,
        spoken_text=moment.spoken_text,
        moment_type=moment.type,
        ingredient_guess=moment.ingredient_guess,
        reference_object=reference_obj,
        anchor_weights=anchor_weights,
    )
    cv_dict = cv_tel.to_dict()
    annotated_bytes = cv_tel.segmentation.annotated_jpeg_bytes
    if annotated_bytes and (not cfg.use_mock_llm or cfg.localstack_endpoint):
        try:
            s3 = make_boto_client("s3", cfg)
            annotated_key = f"recipes/{recipe_id}/moments/{moment.moment_id}/annotated_proof.jpg"
            s3.put_object(
                Bucket=cfg.s3_bucket,
                Key=annotated_key,
                Body=annotated_bytes,
                ContentType="image/jpeg",
            )
            moment.annotated_frame_key = annotated_key
        except Exception:
            if not cfg.use_mock_llm:
                raise

    agent = CulinaryInsightAgent(config=cfg)
    vision = agent.analyze_moment(
        moment=moment,
        family_id=family_id,
        frames_bytes=frames_bytes,
        reference_object=reference_obj,
        anchor_weights=anchor_weights,
        dadi_units=dadi_units,
        cv_telemetry=cv_dict,
        annotated_frame_bytes=annotated_bytes,
    )

    ref_model = ReferenceObject.model_validate(reference_obj) if reference_obj else None
    anchor_models = [AnchorWeight.model_validate(a) for a in anchor_weights]
    dadi_models = [DadiUnit.model_validate(d) for d in dadi_units]

    calibrated = resolve_calibrated_quantity(
        vision=vision,
        spoken_text=moment.spoken_text,
        reference_object=ref_model,
        anchor_weights=anchor_models,
        dadi_units=dadi_models,
    )

    record = {
        "recipe_id": recipe_id,
        "moment_id": moment.moment_id,
        "moment": moment.model_dump(),
        "vision": vision.model_dump(),
        "cv_telemetry": cv_dict,
        "calibrated_quantity": calibrated.model_dump(),
    }
    active_store.save_moment(record)
    return record


def wait_for_human_handler(
    event: dict[str, Any],
    context: Any = None,
    store: RecipeStore | None = None,
) -> dict[str, Any]:
    """Step Functions .waitForTaskToken handler saving taskToken and setting AWAITING_HUMAN_REVIEW."""
    recipe_id = event["recipe_id"]
    task_token = event["task_token"]
    needs_human_ids = event.get("needs_human_moment_ids", [])

    get_store(store).update_recipe(
        recipe_id,
        {
            "status": "AWAITING_HUMAN_REVIEW",
            "task_token": task_token,
            "pending_moment_ids": needs_human_ids,
        },
    )
    return {
        "recipe_id": recipe_id,
        "status": "AWAITING_HUMAN_REVIEW",
        "pending_moment_ids": needs_human_ids,
    }


def recipe_generate_handler(
    event: dict[str, Any],
    context: Any = None,
    store: RecipeStore | None = None,
) -> dict[str, Any]:
    """Step Functions RECIPE_GENERATION handler invoking RecipeWriterAgent."""
    cfg = load_config()
    active_store = get_store(store)
    recipe_id = event["recipe_id"]
    recipe_meta = active_store.get_recipe(recipe_id) or {}
    moment_rows = active_store.get_moments(recipe_id)

    ref_obj = (
        ReferenceObject.model_validate(recipe_meta["reference_object"])
        if recipe_meta.get("reference_object")
        else None
    )
    anchors = [AnchorWeight.model_validate(a) for a in recipe_meta.get("anchor_weights", [])]
    dadi_units = [
        DadiUnit.model_validate(d)
        for d in active_store.get_dadi_units(recipe_meta.get("owner_id", "default_family"))
    ]

    verified_moments: list[VerifiedMoment] = []
    for row in moment_rows:
        moment = DetectedMoment.model_validate(row.get("moment", row))
        vision = VisionMomentAnalysis.model_validate(row["vision"])
        gate = MomentGateResult.model_validate(row["gate"])
        hc = (
            HumanConfirmation.model_validate(row["human_confirmation"])
            if row.get("human_confirmation")
            else None
        )
        qty = resolve_calibrated_quantity(
            vision=vision,
            spoken_text=moment.spoken_text,
            reference_object=ref_obj,
            anchor_weights=anchors,
            dadi_units=dadi_units,
            human_confirmation=hc,
        )
        verified_moments.append(
            VerifiedMoment(
                moment=moment,
                vision=vision,
                gate=gate,
                calibrated_quantity=qty,
                human_confirmation=hc,
            )
        )

    writer = RecipeWriterAgent(config=cfg)
    published = writer.write_recipe(
        recipe_id=recipe_id,
        title=recipe_meta.get("title", "Home Cooking Recipe"),
        owner_id=recipe_meta.get("owner_id", "family_owner"),
        verified_moments=verified_moments,
        reference_object=ref_obj,
        anchor_weights=anchors,
        is_demo=bool(recipe_meta.get("is_demo", False)),
    )
    return {
        "recipe_id": recipe_id,
        "published_recipe": published.model_dump(),
    }


def publish_handler(
    event: dict[str, Any],
    context: Any = None,
    store: RecipeStore | None = None,
) -> dict[str, Any]:
    """Step Functions PUBLISH handler persisting final recipe to DynamoDB and S3."""
    cfg = load_config()
    active_store = get_store(store)
    recipe_id = event["recipe_id"]
    published = event["published_recipe"]

    export_key = f"recipes/{recipe_id}/published_recipe.json"
    try:
        s3 = make_boto_client("s3", cfg)
        s3.put_object(
            Bucket=cfg.s3_bucket,
            Key=export_key,
            Body=json.dumps(published, ensure_ascii=False, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
    except Exception:
        if not cfg.use_mock_llm:
            raise

    recipe_meta = active_store.get_recipe(recipe_id) or {}
    ing_names = [i.get("name", "") for i in published.get("ingredients", [])]
    transcript_parts = [s.get("transcript_snippet", "") for s in published.get("steps", [])]
    classification = classify_recipe(
        title=published.get("title", recipe_meta.get("title", "")),
        transcript=" ".join(transcript_parts),
        ingredients=ing_names,
        moments_count=int(published.get("moments_count", 0)),
        existing=recipe_meta.get("classification"),
    )
    active_store.update_recipe(
        recipe_id,
        {
            "status": "PUBLISHED",
            "is_published": True,
            "published_recipe": published,
            "export_key": export_key,
            "task_token": None,
            "classification": classification,
        },
    )
    return {
        "recipe_id": recipe_id,
        "status": "PUBLISHED",
        "export_key": export_key,
    }
