"""API Gateway REST handlers + Cedar enforcement + local FastAPI app for Andaaz Se."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from backend.agents.vision_agent import VisionAnalyzerAgent
from backend.lambdas.local_runner import (
    LOCAL_MEDIA_ROOT,
    init_pipeline_stages,
    resume_local_pipeline_publish,
    run_local_pipeline_until_gate,
)
from backend.lambdas.polly_service import (
    build_review_prompt_ssml_and_script,
    synthesize_audio_payload,
    synthesize_recipe_audio,
)
from backend.shared.authz import (
    AuthPrincipal,
    CedarAuthorizer,
    family_principal,
    guest_principal,
)
from backend.shared.aws_clients import make_boto_client
from backend.shared.config import AppConfig, load_config, load_dotenv_file

load_dotenv_file()
from backend.shared.schemas import (
    AnchorWeight,
    DadiUnit,
    HumanConfirmation,
    PublishedRecipe,
    ReferenceObject,
)
from backend.shared.store import RecipeStore, get_store
from demo.gajar_ka_halwa_fixture import DEMO_OWNER_ID, DEMO_RECIPE_ID, build_demo_bundle
from demo.generate_demo_assets import DEMO_ASSETS_DIR, ensure_demo_assets

_AUTHORIZER = CedarAuthorizer()
_LOCAL_MEDIA_SIGNING_SECRET = os.environ.get(
    "LOCAL_MEDIA_SIGNING_SECRET", "andaaz-se-local-dev-signing-key"
).encode("utf-8")


def _sign_local_media_query(recipe_id: str, owner_id: str, rel_path: str, ttl_s: int = 900) -> str:
    exp = int(time.time()) + ttl_s
    msg = f"{recipe_id}:{owner_id}:{rel_path}:{exp}".encode("utf-8")
    sig = hmac.new(_LOCAL_MEDIA_SIGNING_SECRET, msg, hashlib.sha256).hexdigest()
    return f"uid={owner_id}&exp={exp}&sig={sig}"


def _verify_local_media_query(recipe_id: str, rel_path: str, uid: str, exp: str, sig: str) -> bool:
    try:
        if int(exp) < int(time.time()):
            return False
    except ValueError:
        return False
    msg = f"{recipe_id}:{uid}:{rel_path}:{exp}".encode("utf-8")
    expected = hmac.new(_LOCAL_MEDIA_SIGNING_SECRET, msg, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, sig)


def extract_principal_from_headers(
    headers: dict[str, str], claims: dict[str, Any] | None = None
) -> AuthPrincipal:
    """Resolve authenticated Cognito user or Guest principal without trusting unverified overrides."""
    if claims and claims.get("sub"):
        return family_principal(str(claims["sub"]))
    cfg = load_config()
    lowered = {k.lower(): v for k, v in headers.items()}
    allow_local_dev = not os.getenv("AWS_LAMBDA_FUNCTION_NAME") and os.getenv(
        "ALLOW_LOCAL_DEMO_HEADER", "true"
    ).lower() == "true"
    allow_demo_hdr = os.getenv("ALLOW_DEMO_SESSION_HEADER", "false").lower() == "true"
    if (cfg.use_mock_llm or allow_local_dev or allow_demo_hdr) and lowered.get("x-demo-user-id"):
        return family_principal(lowered["x-demo-user-id"])
    return guest_principal()


def _enforce(
    principal: AuthPrincipal,
    action: str,
    resource_type: str,
    resource_id: str,
    attrs: dict[str, Any],
) -> None:
    decision = _AUTHORIZER.authorize(principal, action, resource_type, resource_id, attrs)
    if not decision.allowed:
        raise PermissionError(f"Cedar denied {action} on {resource_type}:{resource_id}")


class CreateUploadRequest(BaseModel):
    title: str = "Uploaded Cooking Recipe"
    filename: str = "cooking_video.mp4"
    content_type: str = "video/mp4"
    consent_given: bool = True
    reference_object: ReferenceObject | None = None
    anchor_weights: list[AnchorWeight] = []


class PanCheckBody(BaseModel):
    image_base64: str
    image_format: str = "jpeg"


class AudioRequestBody(BaseModel):
    lang: str = "hinglish"
    scope: str = "full"  # full | overview | step | review
    step_index: int | None = None
    moment_id: str | None = None
    speed: float = 1.0


class DadiUnitBody(BaseModel):
    unit_name: str
    label_hi: str
    equivalent_g: float | None = None
    equivalent_ml: float | None = None
    calibrated_by: str = "Family"
    notes: str | None = None


class AndaazSeService:
    """Shared service layer invoked identically by API Gateway Lambdas and FastAPI dev server."""

    def __init__(self, store: RecipeStore | None = None, config: AppConfig | None = None) -> None:
        self.cfg = config or load_config()
        self.store = get_store(store)

    def get_demo_bundle(self, principal: AuthPrincipal) -> dict[str, Any]:
        _enforce(
            principal,
            "ReadDemoRecipe",
            "Recipe",
            DEMO_RECIPE_ID,
            {"is_demo": True, "is_published": True, "owner_id": DEMO_OWNER_ID},
        )
        return build_demo_bundle()

    def create_upload_presign(
        self,
        principal: AuthPrincipal,
        payload: CreateUploadRequest,
    ) -> dict[str, Any]:
        if not payload.consent_given:
            raise ValueError("Family recording consent must be confirmed before upload.")

        recipe_id = f"rec_{uuid.uuid4().hex[:10]}"
        _enforce(
            principal,
            "UploadVideo",
            "Recipe",
            recipe_id,
            {"is_demo": False, "is_published": False, "owner_id": principal.principal_id},
        )
        safe_name = Path(payload.filename).name or "cooking_video.mp4"
        video_key = f"recipes/{recipe_id}/raw/{safe_name}"
        now = datetime.now(timezone.utc).isoformat()
        self.store.save_recipe(
            {
                "recipe_id": recipe_id,
                "title": payload.title,
                "owner_id": principal.principal_id,
                "is_demo": False,
                "is_published": False,
                "consent_given": True,
                "status": "UPLOADED",
                "stages": init_pipeline_stages(),
                "video_key": video_key,
                "reference_object": payload.reference_object.model_dump()
                if payload.reference_object
                else None,
                "anchor_weights": [a.model_dump() for a in payload.anchor_weights],
                "created_at": now,
                "updated_at": now,
            }
        )
        upload_url = f"/api/local-upload/{recipe_id}/{safe_name}"
        try:
            if (
                not self.cfg.use_mock_llm
                or self.cfg.localstack_endpoint
                or os.getenv("USE_S3_PRESIGN", "false").lower() == "true"
            ):
                s3 = make_boto_client("s3", self.cfg)
                upload_url = s3.generate_presigned_url(
                    "put_object",
                    Params={
                        "Bucket": self.cfg.s3_bucket,
                        "Key": video_key,
                        "ContentType": payload.content_type,
                    },
                    ExpiresIn=900,
                )
        except Exception:
            if not self.cfg.use_mock_llm:
                raise

        return {
            "recipe_id": recipe_id,
            "video_key": video_key,
            "upload_url": upload_url,
            "expires_in": 900,
        }

    def save_local_upload(
        self,
        principal: AuthPrincipal,
        recipe_id: str,
        filename: str,
        raw_bytes: bytes,
    ) -> dict[str, Any]:
        rec = self.store.get_recipe(recipe_id)
        if not rec:
            raise KeyError(f"Recipe {recipe_id} not found")
        _enforce(
            principal,
            "UploadVideo",
            "Recipe",
            recipe_id,
            {
                "is_demo": False,
                "is_published": False,
                "owner_id": rec["owner_id"],
            },
        )
        safe_name = Path(filename).name
        dest = LOCAL_MEDIA_ROOT / "recipes" / recipe_id / "raw" / safe_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)
        return {"recipe_id": recipe_id, "bytes_written": len(raw_bytes)}

    def start_pipeline(
        self,
        principal: AuthPrincipal,
        recipe_id: str,
        background: bool = False,
    ) -> dict[str, Any]:
        rec = self.store.get_recipe(recipe_id)
        if not rec:
            raise KeyError(f"Recipe {recipe_id} not found")
        _enforce(
            principal,
            "UploadVideo",
            "Recipe",
            recipe_id,
            {
                "is_demo": bool(rec.get("is_demo", False)),
                "is_published": bool(rec.get("is_published", False)),
                "owner_id": rec["owner_id"],
            },
        )
        if self.cfg.state_machine_arn:
            sfn = make_boto_client("stepfunctions", self.cfg)
            resp = sfn.start_execution(
                stateMachineArn=self.cfg.state_machine_arn,
                name=f"{recipe_id}-{uuid.uuid4().hex[:6]}",
                input=json.dumps({"recipe_id": recipe_id, "video_key": rec["video_key"]}),
            )
            execution_arn = resp["executionArn"]
            self.store.update_recipe(
                recipe_id, {"status": "PREPARING", "execution_arn": execution_arn}
            )
            return {"recipe_id": recipe_id, "status": "PREPARING", "execution_arn": execution_arn}

        local_video = LOCAL_MEDIA_ROOT / rec["video_key"]
        if local_video.exists():
            if background:
                stages = init_pipeline_stages()
                self.store.update_recipe(recipe_id, {"status": "PREPARING", "stages": stages})

                def _worker() -> None:
                    try:
                        run_local_pipeline_until_gate(
                            recipe_id=recipe_id,
                            video_path=local_video,
                            store=self.store,
                            cfg=self.cfg,
                            stage_delay_s=0.45,
                        )
                    except Exception:
                        # run_local_pipeline_until_gate already marks FAILED + error in store
                        pass

                threading.Thread(target=_worker, daemon=True).start()
                return {"recipe_id": recipe_id, "status": "PREPARING", "stages": stages}

            return run_local_pipeline_until_gate(
                recipe_id=recipe_id,
                video_path=local_video,
                store=self.store,
                cfg=self.cfg,
            )

        execution_arn = f"arn:aws:states:{self.cfg.aws_region}:000000000000:execution:andaaz-se:{recipe_id}"
        self.store.update_recipe(recipe_id, {"status": "PREPARING", "execution_arn": execution_arn})
        return {"recipe_id": recipe_id, "status": "PREPARING", "execution_arn": execution_arn}

    def get_recipe_status(self, principal: AuthPrincipal, recipe_id: str) -> dict[str, Any]:
        if recipe_id == DEMO_RECIPE_ID:
            return self.get_demo_bundle(principal)

        rec = self.store.get_recipe(recipe_id)
        if not rec:
            raise KeyError(f"Recipe {recipe_id} not found")

        is_demo = bool(rec.get("is_demo", False))
        is_pub = bool(rec.get("is_published", False))
        action = "ReadDemoRecipe" if is_demo else "ReadPrivateRecipe"
        _enforce(
            principal,
            action,
            "Recipe",
            recipe_id,
            {"is_demo": is_demo, "is_published": is_pub, "owner_id": rec["owner_id"]},
        )

        moments = self.store.get_moments(recipe_id)
        can_view_video = _AUTHORIZER.authorize(
            principal,
            "ViewRawVideo",
            "VideoAsset",
            recipe_id,
            {"owner_id": rec["owner_id"], "is_demo": is_demo},
        ).allowed

        signed_urls: dict[str, str] = {}
        raw_video_key = rec.get("video_key")
        if can_view_video:
            moment_keys: list[str] = []
            if raw_video_key:
                moment_keys.append(str(raw_video_key))
            for m in moments:
                inner = m.get("moment", m)
                moment_keys.extend(list(inner.get("keyframe_keys", [])))
                if inner.get("clip_key"):
                    moment_keys.append(str(inner["clip_key"]))
                if inner.get("annotated_frame_key"):
                    moment_keys.append(str(inner["annotated_frame_key"]))

            if (
                not self.cfg.use_mock_llm
                or self.cfg.localstack_endpoint
                or os.getenv("USE_S3_PRESIGN", "false").lower() == "true"
            ):
                s3 = make_boto_client("s3", self.cfg)
                for key in moment_keys:
                    signed_urls[key] = s3.generate_presigned_url(
                        "get_object",
                        Params={"Bucket": self.cfg.s3_bucket, "Key": key},
                        ExpiresIn=900,
                    )
            else:
                prefix = f"recipes/{recipe_id}/"
                for key in moment_keys:
                    rel = key[len(prefix) :] if key.startswith(prefix) else key
                    qs = _sign_local_media_query(recipe_id, rec["owner_id"], rel)
                    signed_urls[key] = f"/api/recipes/{recipe_id}/media/{rel}?{qs}"

        return {
            "recipe": rec.get("published_recipe") or rec,
            "status": rec.get("status"),
            "error": rec.get("error"),
            "stages": rec.get("stages", []),
            "video_key": raw_video_key if can_view_video else None,
            "extraction_summary": rec.get("extraction_summary"),
            "pending_moment_ids": rec.get("pending_moment_ids", []),
            "moments": moments if can_view_video else [],
            "signed_urls": signed_urls,
        }

    def list_recipes(self, principal: AuthPrincipal) -> dict[str, Any]:
        """List accessible demo + user recipes for Recipe Library & Comparison."""
        demo = build_demo_bundle()
        demo_rec = demo["recipe"]
        items: list[dict[str, Any]] = [
            {
                "recipe_id": demo_rec["recipe_id"],
                "title": demo_rec["title"],
                "subtitle": demo_rec.get("subtitle", ""),
                "cuisine": (demo.get("extraction_summary") or {}).get("cuisine", "North Indian Winter"),
                "status": "PUBLISHED",
                "is_demo": True,
                "created_at": demo_rec.get("created_at", ""),
                "moments_count": demo_rec.get("moments_count", 0),
                "ingredients_count": len(demo_rec.get("ingredients", [])),
                "ingredients": demo_rec.get("ingredients", []),
                "steps_count": len(demo_rec.get("steps", [])),
            }
        ]
        if principal.principal_id and principal.principal_id != "guest":
            for rec in self.store.list_recipes(owner_id=principal.principal_id):
                if rec.get("is_demo"):
                    continue
                pub = rec.get("published_recipe") or {}
                summary = rec.get("extraction_summary") or {}
                items.append(
                    {
                        "recipe_id": rec["recipe_id"],
                        "title": pub.get("title") or rec.get("title") or "Untitled Recipe",
                        "subtitle": pub.get("subtitle") or summary.get("cooking_method", ""),
                        "cuisine": summary.get("cuisine", "Home Cooking"),
                        "status": rec.get("status", "UPLOADED"),
                        "is_demo": False,
                        "created_at": rec.get("created_at", ""),
                        "moments_count": pub.get("moments_count") or len(self.store.get_moments(rec["recipe_id"])),
                        "ingredients_count": len(pub.get("ingredients", [])),
                        "ingredients": pub.get("ingredients", []),
                        "steps_count": len(pub.get("steps", [])),
                    }
                )
        return {"recipes": items}

    def submit_hitl_confirmation(
        self,
        principal: AuthPrincipal,
        recipe_id: str,
        moment_id: str,
        body: HumanConfirmation,
    ) -> dict[str, Any]:
        rec = self.store.get_recipe(recipe_id)
        if not rec:
            raise KeyError(f"Recipe {recipe_id} not found")
        _enforce(
            principal,
            "SubmitHitlConfirmation",
            "Recipe",
            recipe_id,
            {
                "is_demo": bool(rec.get("is_demo", False)),
                "is_published": bool(rec.get("is_published", False)),
                "owner_id": rec["owner_id"],
            },
        )
        moment = self.store.get_moment(recipe_id, moment_id)
        if not moment:
            raise KeyError(f"Moment {moment_id} not found")

        moment["human_confirmation"] = body.model_dump()
        moment["status"] = "VERIFIED"
        self.store.save_moment(moment)

        if body.save_as_dadi_unit and body.confirmed_max > 0:
            avg_val = round((body.confirmed_min + body.confirmed_max) / 2.0, 1)
            unit_doc = DadiUnit(
                family_id=rec["owner_id"],
                unit_name=body.save_as_dadi_unit,
                label_hi=body.save_as_dadi_unit.replace("dadi_", "").title(),
                equivalent_g=avg_val if body.unit == "g" else None,
                equivalent_ml=avg_val if body.unit == "ml" else None,
                calibrated_by=body.confirmed_by,
            )
            self.store.save_dadi_unit(unit_doc.model_dump())

        pending = [mid for mid in rec.get("pending_moment_ids", []) if mid != moment_id]
        self.store.update_recipe(recipe_id, {"pending_moment_ids": pending})

        resumed = False
        task_token = rec.get("task_token")
        if not pending and task_token:
            if str(task_token).startswith("local-task-"):
                resume_local_pipeline_publish(recipe_id=recipe_id, store=self.store, cfg=self.cfg)
                resumed = True
            else:
                sfn = make_boto_client("stepfunctions", self.cfg)
                sfn.send_task_success(
                    taskToken=task_token,
                    output=json.dumps({"recipe_id": recipe_id, "human_reviewed": True}),
                )
                self.store.update_recipe(recipe_id, {"status": "GENERATING", "task_token": None})
                resumed = True

        return {
            "recipe_id": recipe_id,
            "moment_id": moment_id,
            "remaining_pending": pending,
            "workflow_resumed": resumed,
        }

    def run_pan_check(
        self,
        principal: AuthPrincipal,
        recipe_id: str,
        step_id: str,
        body: PanCheckBody,
    ) -> dict[str, Any]:
        if recipe_id == DEMO_RECIPE_ID:
            _enforce(
                principal,
                "RunPanCheck",
                "Recipe",
                DEMO_RECIPE_ID,
                {"is_demo": True, "is_published": True, "owner_id": DEMO_OWNER_ID},
            )
            demo = build_demo_bundle()["recipe"]
            step = next((s for s in demo["steps"] if s["step_id"] == step_id), demo["steps"][-1])
            target_cue = step["visual_cue_description"]
        else:
            rec = self.store.get_recipe(recipe_id)
            if not rec:
                raise KeyError(f"Recipe {recipe_id} not found")
            _enforce(
                principal,
                "RunPanCheck",
                "Recipe",
                recipe_id,
                {
                    "is_demo": bool(rec.get("is_demo", False)),
                    "is_published": bool(rec.get("is_published", False)),
                    "owner_id": rec["owner_id"],
                },
            )
            pub = rec.get("published_recipe") or {}
            steps = pub.get("steps", [])
            step = next((s for s in steps if s["step_id"] == step_id), None)
            if not step:
                raise KeyError(f"Step {step_id} not found")
            target_cue = step["visual_cue_description"]

        image_bytes = base64.b64decode(body.image_base64)
        agent = VisionAnalyzerAgent(config=self.cfg)
        result = agent.check_pan(
            recipe_id=recipe_id,
            step_id=step_id,
            target_visual_cue=target_cue,
            image_bytes=image_bytes,
            image_format=body.image_format,
        )
        return result.model_dump()

    def get_recipe_audio(
        self,
        principal: AuthPrincipal,
        recipe_id: str,
        lang: str = "hinglish",
        scope: str = "full",
        step_index: int | None = None,
        moment_id: str | None = None,
        speed: float = 1.0,
    ) -> dict[str, Any]:
        is_demo_req = recipe_id in {DEMO_RECIPE_ID, "demo_gajar_halwa"}
        canon_id = DEMO_RECIPE_ID if is_demo_req else recipe_id
        if scope == "review" and moment_id:
            bundle = build_demo_bundle() if is_demo_req else None
            if is_demo_req:
                _enforce(
                    principal,
                    "ReadDemoRecipe",
                    "Recipe",
                    DEMO_RECIPE_ID,
                    {"is_demo": True, "is_published": True, "owner_id": DEMO_OWNER_ID},
                )
                moments = bundle["moment_analyses"] if bundle else []
                hit = next((m for m in moments if m["moment"]["moment_id"] == moment_id), None)
                if not hit:
                    raise KeyError(f"Moment {moment_id} not found")
                q = hit["vision"].get("question_for_human") or hit["gate"].get("question_for_human") or hit["moment"]["spoken_text"]
                h_phrase = hit["vision"].get("hinglish_phrase") or hit["moment"].get("hinglish_phrase")
            else:
                rec = self.store.get_recipe(recipe_id)
                if not rec:
                    raise KeyError(f"Recipe {recipe_id} not found")
                _enforce(
                    principal,
                    "ReadPrivateRecipe",
                    "Recipe",
                    recipe_id,
                    {
                        "is_demo": bool(rec.get("is_demo", False)),
                        "is_published": bool(rec.get("is_published", False)),
                        "owner_id": rec["owner_id"],
                    },
                )
                row = self.store.get_moment(recipe_id, moment_id)
                if not row:
                    raise KeyError(f"Moment {moment_id} not found")
                q = row.get("vision", {}).get("question_for_human") or row.get("gate", {}).get("question_for_human") or row.get("moment", {}).get("spoken_text", "")
                h_phrase = row.get("vision", {}).get("hinglish_phrase") or row.get("moment", {}).get("hinglish_phrase")
            ssml, script = build_review_prompt_ssml_and_script(
                question_text=q, hinglish_phrase=h_phrase, lang=lang, speed=speed
            )
            return synthesize_audio_payload(
                recipe_id=recipe_id,
                scope_slug=f"review_{moment_id}",
                ssml=ssml,
                script=script,
                lang=lang,
                config=self.cfg,
            )

        if is_demo_req:
            _enforce(
                principal,
                "ReadDemoRecipe",
                "Recipe",
                DEMO_RECIPE_ID,
                {"is_demo": True, "is_published": True, "owner_id": DEMO_OWNER_ID},
            )
            recipe = PublishedRecipe.model_validate(build_demo_bundle()["recipe"])
            recipe.recipe_id = canon_id
        else:
            rec = self.store.get_recipe(recipe_id)
            if not rec:
                raise KeyError(f"Recipe {recipe_id} not found")
            _enforce(
                principal,
                "ReadPrivateRecipe",
                "Recipe",
                recipe_id,
                {
                    "is_demo": bool(rec.get("is_demo", False)),
                    "is_published": bool(rec.get("is_published", False)),
                    "owner_id": rec["owner_id"],
                },
            )
            pub = rec.get("published_recipe")
            if not pub:
                raise KeyError(f"Recipe {recipe_id} is not published yet")
            recipe = PublishedRecipe.model_validate(pub)

        return synthesize_recipe_audio(
            recipe=recipe,
            lang=lang,
            config=self.cfg,
            scope=scope,
            step_index=step_index,
            speed=speed,
        )

    def resolve_private_media_path(
        self,
        principal: AuthPrincipal,
        recipe_id: str,
        asset_path: str,
    ) -> Path:
        rec = self.store.get_recipe(recipe_id)
        if not rec:
            raise KeyError(f"Recipe {recipe_id} not found")
        _enforce(
            principal,
            "ViewRawVideo",
            "VideoAsset",
            recipe_id,
            {"owner_id": rec["owner_id"], "is_demo": bool(rec.get("is_demo", False))},
        )
        base = (LOCAL_MEDIA_ROOT / "recipes" / recipe_id).resolve()
        target = (base / asset_path).resolve()
        if not str(target).startswith(str(base)) or not target.exists():
            raise KeyError("Media asset not found")
        return target

    def save_dadi_unit(self, principal: AuthPrincipal, body: DadiUnitBody) -> dict[str, Any]:
        _enforce(
            principal,
            "ManageDadiUnits",
            "DadiUnits",
            principal.principal_id,
            {"owner_id": principal.principal_id},
        )
        unit = DadiUnit(
            family_id=principal.principal_id,
            unit_name=body.unit_name,
            label_hi=body.label_hi,
            equivalent_g=body.equivalent_g,
            equivalent_ml=body.equivalent_ml,
            calibrated_by=body.calibrated_by,
            notes=body.notes,
        )
        self.store.save_dadi_unit(unit.model_dump())
        return unit.model_dump()

    def delete_my_data(self, principal: AuthPrincipal, recipe_id: str) -> dict[str, Any]:
        rec = self.store.get_recipe(recipe_id)
        if not rec:
            raise KeyError(f"Recipe {recipe_id} not found")
        _enforce(
            principal,
            "DeleteMyData",
            "Recipe",
            recipe_id,
            {
                "is_demo": bool(rec.get("is_demo", False)),
                "is_published": bool(rec.get("is_published", False)),
                "owner_id": rec["owner_id"],
            },
        )
        deleted_s3_count = 0
        try:
            if not self.cfg.use_mock_llm or self.cfg.localstack_endpoint:
                s3 = make_boto_client("s3", self.cfg)
                prefix = f"recipes/{recipe_id}/"
                paginator = s3.get_paginator("list_objects_v2")
                for page in paginator.paginate(Bucket=self.cfg.s3_bucket, Prefix=prefix):
                    objs = [{"Key": o["Key"]} for o in page.get("Contents", [])]
                    if objs:
                        s3.delete_objects(Bucket=self.cfg.s3_bucket, Delete={"Objects": objs})
                        deleted_s3_count += len(objs)
        except Exception:
            if not self.cfg.use_mock_llm:
                raise

        local_dir = LOCAL_MEDIA_ROOT / "recipes" / recipe_id
        if local_dir.exists():
            shutil.rmtree(local_dir, ignore_errors=True)

        self.store.delete_recipe_data(recipe_id)
        return {
            "recipe_id": recipe_id,
            "deleted": True,
            "deleted_s3_objects": deleted_s3_count,
        }


def create_app(store: RecipeStore | None = None, config: AppConfig | None = None) -> FastAPI:
    """Create FastAPI app for local development and tests."""
    app = FastAPI(title="Andaaz Se — Culinary Computer Vision Analyzer")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    svc = AndaazSeService(store=store, config=config)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "andaaz-se"}

    @app.get("/demo/recipe")
    def get_demo(request: Request) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        return svc.get_demo_bundle(principal)

    @app.get("/demo/media/{asset_path:path}")
    def get_demo_media(asset_path: str) -> FileResponse:
        ensure_demo_assets()
        base = DEMO_ASSETS_DIR.resolve()
        target = (base / asset_path).resolve()
        if not str(target).startswith(str(base)) or not target.exists():
            raise HTTPException(status_code=404, detail="Demo media asset not found")
        media_type = "video/mp4" if target.suffix == ".mp4" else "image/jpeg"
        return FileResponse(path=target, media_type=media_type)

    @app.get("/recipes/{recipe_id}/audio-cache/{filename}")
    def get_cached_audio_file(recipe_id: str, filename: str) -> FileResponse:
        from backend.lambdas import polly_service as _ps

        safe_name = Path(filename).name
        base = (_ps.LOCAL_AUDIO_CACHE_ROOT / recipe_id / "audio").resolve()
        target = (base / safe_name).resolve()
        if not str(target).startswith(str(base)) or not target.exists():
            raise HTTPException(status_code=404, detail="Audio clip not found")
        return FileResponse(path=target, media_type="audio/mpeg")

    @app.post("/demo/audio")
    def get_demo_audio(body: AudioRequestBody, request: Request) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        try:
            return svc.get_recipe_audio(
                principal,
                DEMO_RECIPE_ID,
                lang=body.lang,
                scope=body.scope,
                step_index=body.step_index,
                moment_id=body.moment_id,
                speed=body.speed,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/recipes/upload-url")
    def presign_upload(body: CreateUploadRequest, request: Request) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        try:
            return svc.create_upload_presign(principal, body)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/local-upload/{recipe_id}/{filename}")
    async def local_upload(recipe_id: str, filename: str, request: Request) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        raw = await request.body()
        try:
            return svc.save_local_upload(principal, recipe_id, filename, raw)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/recipes/{recipe_id}/start")
    def start_recipe(recipe_id: str, request: Request, background: bool = False) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        try:
            return svc.start_pipeline(principal, recipe_id, background=background)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/recipes/{recipe_id}/media/{asset_path:path}")
    def get_private_media(recipe_id: str, asset_path: str, request: Request) -> FileResponse:
        qp = request.query_params
        uid = qp.get("uid", "")
        exp = qp.get("exp", "")
        sig = qp.get("sig", "")
        if uid and exp and sig and _verify_local_media_query(recipe_id, asset_path, uid, exp, sig):
            principal = family_principal(uid)
        else:
            principal = extract_principal_from_headers(dict(request.headers))
        try:
            target = svc.resolve_private_media_path(principal, recipe_id, asset_path)
            suf = target.suffix.lower()
            media_type = (
                "video/mp4"
                if suf == ".mp4"
                else "video/quicktime"
                if suf == ".mov"
                else "video/webm"
                if suf == ".webm"
                else "image/jpeg"
            )
            return FileResponse(path=target, media_type=media_type)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/recipes")
    def list_recipes(request: Request) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        return svc.list_recipes(principal)

    @app.get("/recipes/{recipe_id}/stream")
    def stream_recipe(recipe_id: str, request: Request) -> StreamingResponse:
        uid = request.query_params.get("uid", "")
        allow_local_dev = not os.getenv("AWS_LAMBDA_FUNCTION_NAME") and os.getenv(
            "ALLOW_LOCAL_DEMO_HEADER", "true"
        ).lower() == "true"
        if (svc.cfg.use_mock_llm or allow_local_dev) and uid:
            principal = family_principal(uid)
        else:
            principal = extract_principal_from_headers(dict(request.headers))

        def _event_gen():
            last_payload = ""
            terminal = {"AWAITING_HUMAN_REVIEW", "PUBLISHED", "FAILED"}
            deadline = time.time() + 120.0
            while time.time() < deadline:
                try:
                    snap = svc.get_recipe_status(principal, recipe_id)
                except PermissionError as exc:
                    yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"
                    return
                except KeyError as exc:
                    yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"
                    return

                payload = json.dumps(snap, ensure_ascii=False, default=str)
                if payload != last_payload:
                    yield f"data: {payload}\n\n"
                    last_payload = payload

                if snap.get("status") in terminal:
                    return
                time.sleep(0.22)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/recipes/{recipe_id}")
    def get_recipe(recipe_id: str, request: Request) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        try:
            return svc.get_recipe_status(principal, recipe_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/recipes/{recipe_id}/moments/{moment_id}/confirm")
    def confirm_moment(
        recipe_id: str, moment_id: str, body: HumanConfirmation, request: Request
    ) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        try:
            return svc.submit_hitl_confirmation(principal, recipe_id, moment_id, body)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/recipes/{recipe_id}/steps/{step_id}/pan-check")
    def pan_check(
        recipe_id: str, step_id: str, body: PanCheckBody, request: Request
    ) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        try:
            return svc.run_pan_check(principal, recipe_id, step_id, body)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/recipes/{recipe_id}/audio")
    def recipe_audio(recipe_id: str, body: AudioRequestBody, request: Request) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        try:
            return svc.get_recipe_audio(
                principal,
                recipe_id,
                lang=body.lang,
                scope=body.scope,
                step_index=body.step_index,
                moment_id=body.moment_id,
                speed=body.speed,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/recipes/{recipe_id}/steps/{step_index}/audio")
    def recipe_step_audio(
        recipe_id: str,
        step_index: int,
        request: Request,
        lang: str = "hinglish",
        speed: float = 1.0,
    ) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        try:
            return svc.get_recipe_audio(
                principal,
                recipe_id,
                lang=lang,
                scope="step",
                step_index=step_index,
                speed=speed,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/dadi-units")
    def save_dadi_unit(body: DadiUnitBody, request: Request) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        try:
            return svc.save_dadi_unit(principal, body)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.delete("/recipes/{recipe_id}")
    def delete_recipe(recipe_id: str, request: Request) -> dict[str, Any]:
        principal = extract_principal_from_headers(dict(request.headers))
        try:
            return svc.delete_my_data(principal, recipe_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()


def _apigw_response(status_code: int, body: Any) -> dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Content-Type,Authorization,x-demo-user-id",
            "Access-Control-Allow-Methods": "GET,POST,DELETE,OPTIONS",
        },
        "body": json.dumps(body, ensure_ascii=False),
    }


def api_lambda_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """AWS API Gateway Proxy Lambda entrypoint delegating to AndaazSeService."""
    method = event.get("httpMethod", "GET").upper()
    if method == "OPTIONS":
        return _apigw_response(200, {"ok": True})

    raw_path = event.get("path", "/")
    stage = str(event.get("requestContext", {}).get("stage") or "")
    path = raw_path[len(f"/{stage}") :] if stage and raw_path.startswith(f"/{stage}/") else raw_path
    path_params = event.get("pathParameters") or {}
    headers = event.get("headers") or {}
    claims = event.get("requestContext", {}).get("authorizer", {}).get("claims")
    principal = extract_principal_from_headers(headers, claims=claims)
    svc = AndaazSeService()
    body_raw = event.get("body") or "{}"
    body_dict = json.loads(body_raw) if isinstance(body_raw, str) else body_raw

    try:
        if method == "GET" and path == "/health":
            return _apigw_response(200, {"status": "ok", "service": "andaaz-se"})
        if method == "GET" and path == "/recipes":
            return _apigw_response(200, svc.list_recipes(principal))
        if method == "GET" and path == "/demo/recipe":
            return _apigw_response(200, svc.get_demo_bundle(principal))
        if method == "GET" and path.startswith("/demo/media/"):
            ensure_demo_assets()
            rel = path[len("/demo/media/") :]
            base = DEMO_ASSETS_DIR.resolve()
            target = (base / rel).resolve()
            if not str(target).startswith(str(base)) or not target.exists():
                return _apigw_response(404, {"error": "Demo media asset not found"})
            media_type = "video/mp4" if target.suffix == ".mp4" else "image/jpeg"
            return {
                "statusCode": 200,
                "isBase64Encoded": True,
                "headers": {
                    "Content-Type": media_type,
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Headers": "Content-Type,Authorization,x-demo-user-id",
                    "Access-Control-Allow-Methods": "GET,OPTIONS",
                },
                "body": base64.b64encode(target.read_bytes()).decode("ascii"),
            }
        if method == "POST" and path == "/demo/audio":
            ab = AudioRequestBody(**body_dict)
            return _apigw_response(
                200,
                svc.get_recipe_audio(
                    principal,
                    DEMO_RECIPE_ID,
                    lang=ab.lang,
                    scope=ab.scope,
                    step_index=ab.step_index,
                    moment_id=ab.moment_id,
                    speed=ab.speed,
                ),
            )
        if method == "POST" and path == "/recipes/upload-url":
            return _apigw_response(
                200, svc.create_upload_presign(principal, CreateUploadRequest(**body_dict))
            )
        if method == "POST" and path.endswith("/start"):
            return _apigw_response(200, svc.start_pipeline(principal, path_params["recipe_id"]))
        if method == "POST" and path.endswith("/audio"):
            ab = AudioRequestBody(**body_dict)
            return _apigw_response(
                200,
                svc.get_recipe_audio(
                    principal,
                    path_params["recipe_id"],
                    lang=ab.lang,
                    scope=ab.scope,
                    step_index=ab.step_index,
                    moment_id=ab.moment_id,
                    speed=ab.speed,
                ),
            )
        if method == "GET" and "/steps/" in path and path.endswith("/audio"):
            qparams = event.get("queryStringParameters") or {}
            step_idx = int(path_params.get("step_index") or path_params.get("step_id") or 1)
            rec_id = path_params.get("recipe_id", DEMO_RECIPE_ID)
            if "/recipes/demo" in path:
                rec_id = DEMO_RECIPE_ID
            return _apigw_response(
                200,
                svc.get_recipe_audio(
                    principal,
                    rec_id,
                    lang=str(qparams.get("lang", "hinglish")),
                    scope="step",
                    step_index=step_idx,
                    speed=float(qparams.get("speed", 1.0)),
                ),
            )
        if method == "GET" and path.startswith("/recipes/"):
            return _apigw_response(
                200, svc.get_recipe_status(principal, path_params["recipe_id"])
            )
        if method == "POST" and "/moments/" in path and path.endswith("/confirm"):
            return _apigw_response(
                200,
                svc.submit_hitl_confirmation(
                    principal,
                    path_params["recipe_id"],
                    path_params["moment_id"],
                    HumanConfirmation(**body_dict),
                ),
            )
        if method == "POST" and "/steps/" in path and path.endswith("/pan-check"):
            return _apigw_response(
                200,
                svc.run_pan_check(
                    principal,
                    path_params["recipe_id"],
                    path_params["step_id"],
                    PanCheckBody(**body_dict),
                ),
            )
        if method == "POST" and path == "/dadi-units":
            return _apigw_response(200, svc.save_dadi_unit(principal, DadiUnitBody(**body_dict)))
        if method == "DELETE" and path.startswith("/recipes/"):
            return _apigw_response(
                200, svc.delete_my_data(principal, path_params["recipe_id"])
            )
        return _apigw_response(404, {"error": f"Route not found: {method} {path}"})
    except PermissionError as exc:
        return _apigw_response(403, {"error": str(exc)})
    except KeyError as exc:
        return _apigw_response(404, {"error": str(exc)})
    except Exception as exc:
        return _apigw_response(400, {"error": str(exc)})
