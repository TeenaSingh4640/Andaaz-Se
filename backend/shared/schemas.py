"""Strict Pydantic schemas enforcing grounding, gesture analysis, uncertainty, and traceability."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator

SourceType = Literal["spoken", "seen", "weighed", "human_confirmed"]
ConfidenceLevel = Literal["high", "medium", "low"]
QuantityUnit = Literal["tbsp", "tsp", "g", "ml", "katori", "pinch", "handful"]
QuantityBasis = Literal[
    "hand_biometric",
    "utensil_anchor",
    "gesture",
    "reference_object",
    "anchor_weight",
    "dadi_unit",
    "relative",
    "not_visible",
]
MomentAction = Literal["add", "stir", "wait", "check"]
MomentType = Literal["quantity", "visual_cue", "time", "action"]
TrustBadge = Literal["Verified by Family", "Estimated from Video", "Anchored to Scale"]
RecipeStatus = Literal[
    "UPLOADED",
    "PREPARING",
    "TRANSCRIBING",
    "ANALYZING",
    "AWAITING_HUMAN_REVIEW",
    "GENERATING",
    "PUBLISHED",
    "FAILED",
]


class GestureAnalysis(BaseModel):
    """Physical hand gesture or utensil pour breakdown observed across frames."""

    hand_or_utensil: str = Field(min_length=1)
    fill_observation: str = Field(min_length=1)
    reference_comparison: str = Field(min_length=1)


class VisionQuantity(BaseModel):
    """Numeric range quantity returned by the VisionAnalyzerAgent."""

    min: float = Field(ge=0)
    max: float = Field(ge=0)
    unit: QuantityUnit
    approx_household_equivalent: str | None = None
    basis: QuantityBasis

    @model_validator(mode="after")
    def validate_range(self) -> "VisionQuantity":
        if self.max < self.min:
            raise ValueError(f"quantity.max ({self.max}) must be >= quantity.min ({self.min})")
        return self


class VisualCue(BaseModel):
    """Visual state of the food at a keyframe."""

    description: str = Field(min_length=1)
    best_frame_index: int = Field(ge=0)


class VisionMomentAnalysis(BaseModel):
    """Strict multimodal output schema required from VisionAnalyzerAgent."""

    moment_id: str = Field(min_length=1)
    spoken_phrase: str = Field(min_length=1)
    hinglish_phrase: str | None = None
    english_translation: str | None = None
    ingredient: str = Field(min_length=1)
    action: MomentAction
    gesture_analysis: GestureAnalysis
    quantity: VisionQuantity
    visual_cue: VisualCue
    sound_cue: str | None = None
    time_cue_seconds: float | None = Field(default=None, ge=0)
    heat_flame_level: str | None = None
    prep_note: str | None = None
    camera_blind_cue: str | None = None
    confidence: ConfidenceLevel
    evidence: list[str] = Field(min_length=1)
    conflicts_with_speech: bool = False
    speech_mismatch_reason: str | None = None
    needs_human: bool = False
    question_for_human: str | None = None
    cv_uncertainty_score: float | None = Field(default=None, ge=0, le=1)
    cv_telemetry: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_human_question(self) -> "VisionMomentAnalysis":
        if self.needs_human and not self.question_for_human:
            raise ValueError("question_for_human is required when needs_human is True")
        return self


class CalibratedQuantity(BaseModel):
    """Grounded quantity attached to final recipe ingredients and verified moments."""

    min: float = Field(ge=0)
    max: float = Field(ge=0)
    unit: QuantityUnit
    approx_household_equivalent: str | None = None
    source: SourceType
    confidence: ConfidenceLevel
    basis: QuantityBasis | None = None
    trust_badge: TrustBadge = "Estimated from Video"
    note: str | None = None

    @model_validator(mode="after")
    def validate_range(self) -> "CalibratedQuantity":
        if self.max < self.min:
            raise ValueError(f"max ({self.max}) must be >= min ({self.min})")
        return self


class ReferenceObject(BaseModel):
    """Known vessel/utensil tagged in Frame 1 for visual scale anchoring."""

    name: str = Field(min_length=1)
    volume_ml: float | None = Field(default=None, gt=0)
    weight_g: float | None = Field(default=None, gt=0)
    frame_index: int = Field(default=0, ge=0)
    notes: str | None = None
    bbox_norm: list[float] | None = None  # [x1, y1, x2, y2] normalized 0..1 on Frame 1
    expected_cm: float | None = Field(default=None, gt=0)


class AnchorWeight(BaseModel):
    """Pre-cook kitchen-scale total weight/volume for an ingredient."""

    ingredient: str = Field(min_length=1)
    total_amount: float = Field(gt=0)
    unit: Literal["g", "ml", "kg", "l"]
    notes: str | None = None


class DadiUnit(BaseModel):
    """Personal calibrated unit for a family's dadi (e.g. dadi_mutthi)."""

    family_id: str = Field(min_length=1)
    unit_name: str = Field(min_length=1)
    label_hi: str = Field(min_length=1)
    equivalent_g: float | None = Field(default=None, gt=0)
    equivalent_ml: float | None = Field(default=None, gt=0)
    calibrated_by: str = Field(min_length=1)
    notes: str | None = None


class DetectedMoment(BaseModel):
    """Candidate moment extracted from word-level Hinglish transcript."""

    moment_id: str = Field(min_length=1)
    recipe_id: str = Field(min_length=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    spoken_text: str = Field(min_length=1)
    original_text: str | None = None
    hinglish_phrase: str | None = None
    hinglish_text: str | None = None
    english_translation: str | None = None
    english_text: str | None = None
    source_language: str | None = None
    detected_language: str | None = None
    matched_phrase: str | None = None
    ingredient_guess: str = Field(min_length=1)
    heat_flame_level: str | None = None
    type: MomentType
    is_camera_blind: bool = False
    camera_blind_reason: str | None = None
    keyframe_keys: list[str] = Field(default_factory=list)
    annotated_frame_key: str | None = None
    clip_key: str | None = None
    before_frame_key: str | None = None
    after_frame_key: str | None = None

    @model_validator(mode="after")
    def validate_times(self) -> "DetectedMoment":
        if self.end_ms < self.start_ms:
            raise ValueError("end_ms must be >= start_ms")
        return self


class OpenEndedMomentCandidate(BaseModel):
    """Open-ended culinary moment inferred visually/textually across any language or silent video."""

    approx_timestamp_s: float = Field(ge=0.0)
    end_timestamp_s: float | None = Field(default=None, ge=0.0)
    spoken_or_visual_cue: str = Field(min_length=1)
    hinglish_translation: str | None = None
    english_translation: str | None = None
    ingredient: str = Field(min_length=1)
    utensil: str | None = None
    heat_flame_level: str | None = None
    moment_type: MomentType = "action"
    is_camera_blind: bool = False
    camera_blind_reason: str | None = None


class OpenEndedRecipeExtraction(BaseModel):
    """Zero-template open-ended dish, cuisine, ingredient, and utensil extraction via Bedrock Multimodal."""

    dish_name: str = Field(min_length=1)
    hinglish_title: str | None = None
    source_language: str = "auto"
    cuisine: str = "Home-Style"
    cooking_method: str = Field(min_length=1)
    ingredients: list[str] = Field(default_factory=list)
    utensils: list[str] = Field(default_factory=list)
    cooking_stages: list[str] = Field(default_factory=list)
    open_ended_moments: list[OpenEndedMomentCandidate] = Field(default_factory=list)
    visual_observations: list[str] = Field(default_factory=list)


class VideoExtractionSummary(BaseModel):
    """Stage A structured overview extracted from audio + transcript + video metadata."""

    recipe_id: str
    dish_name: str = "Home-Style Recipe"
    cuisine: str = ""
    source_language: str = "auto"
    detected_language: str = "auto"
    hinglish_transcript: str = ""
    original_transcript: str = ""
    cooking_method: str = ""
    extraction_mode: str = "hybrid_cv_rule"
    duration_ms: int = 0
    fps: float = 0.0
    resolution: str = "unknown"
    full_transcript: str = ""
    ingredients_mentioned: list[str] = Field(default_factory=list)
    utensils_mentioned: list[str] = Field(default_factory=list)
    cooking_stages: list[str] = Field(default_factory=list)
    vague_phrases: list[dict[str, Any]] = Field(default_factory=list)
    visual_cues: list[dict[str, Any]] = Field(default_factory=list)
    time_flame_cues: list[dict[str, Any]] = Field(default_factory=list)
    camera_blind_cues: list[dict[str, Any]] = Field(default_factory=list)


class MomentGateResult(BaseModel):
    """Deterministic confidence-gate evaluation for a single moment."""

    moment_id: str
    status: Literal["VERIFIED", "NEEDS_HUMAN"]
    reasons: list[str] = Field(default_factory=list)
    ask_dadi_cue: bool = False
    question_for_human: str | None = None


class HumanConfirmation(BaseModel):
    """Family member HITL confirmation/override payload."""

    moment_id: str = Field(min_length=1)
    confirmed_min: float = Field(ge=0)
    confirmed_max: float = Field(ge=0)
    unit: QuantityUnit
    ask_dadi_note: str | None = None
    save_as_dadi_unit: str | None = None
    confirmed_by: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_range(self) -> "HumanConfirmation":
        if self.confirmed_max < self.confirmed_min:
            raise ValueError("confirmed_max must be >= confirmed_min")
        return self


class VerifiedMoment(BaseModel):
    """Moment combining transcript window, vision reading, gate status, and optional human confirmation."""

    moment: DetectedMoment
    vision: VisionMomentAnalysis
    gate: MomentGateResult
    calibrated_quantity: CalibratedQuantity
    human_confirmation: HumanConfirmation | None = None


class RecipeIngredient(BaseModel):
    """Ingredient entry strictly grounded to a verified moment."""

    name: str = Field(min_length=1)
    quantity: CalibratedQuantity
    moment_id: str = Field(min_length=1)
    transcript_snippet: str = Field(min_length=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)


class NormalizedSegment(BaseModel):
    """Timestamp-preserving multilingual -> Hinglish + English segment preserving strict grounding."""

    segment_id: str = Field(min_length=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    original_text: str = Field(min_length=1)
    detected_language: str = Field(min_length=1)
    hinglish_text: str = Field(min_length=1)
    english_text: str = Field(min_length=1)


class RecipeStep(BaseModel):
    """Beginner-proof recipe step linked to transcript snippet and video timestamp/clip."""

    step_number: int = Field(ge=1)
    step_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    english_text: str | None = None
    hinglish_instruction: str | None = None
    hinglish_text: str | None = None
    original_text: str | None = None
    detected_language: str | None = None
    hinglish_cue: str | None = None
    english_translation: str | None = None
    visual_cue_description: str = Field(min_length=1)
    heat_flame_level: str | None = None
    sound_cue: str | None = None
    moment_id: str = Field(min_length=1)
    transcript_snippet: str = Field(min_length=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    clip_key: str | None = None
    keyframe_keys: list[str] = Field(default_factory=list)
    best_frame_index: int = Field(default=0, ge=0)
    ask_dadi_cue: str | None = None
    family_note: str | None = None
    trust_badge: TrustBadge = "Estimated from Video"
    ingredients_used: list[RecipeIngredient] = Field(default_factory=list)


class PublishedRecipe(BaseModel):
    """Complete Andaaz Se grounded recipe output artifact."""

    recipe_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    subtitle: str = "Andaaz Se — Culinary Computer Vision Recipe"
    detected_language: str = "Hinglish"
    owner_id: str = Field(min_length=1)
    is_demo: bool = False
    status: RecipeStatus = "PUBLISHED"
    created_at: str
    updated_at: str
    reference_object: ReferenceObject | None = None
    anchor_weights: list[AnchorWeight] = Field(default_factory=list)
    ingredients: list[RecipeIngredient] = Field(default_factory=list)
    steps: list[RecipeStep] = Field(default_factory=list)
    polly_audio_keys: dict[str, str] = Field(default_factory=dict)
    moments_count: int = Field(ge=0)
    human_confirmed_count: int = Field(ge=0)


class PanCheckResult(BaseModel):
    """Live cook-along visual comparison against Dadi's target step visual cue."""

    recipe_id: str
    step_id: str
    status: Literal["ready", "keep_cooking", "needs_attention", "unclear"]
    visual_assessment: str = Field(min_length=1)
    guidance: str = Field(min_length=1)
    confidence: ConfidenceLevel
    evidence: list[str] = Field(min_length=1)
    matched_cue: str
