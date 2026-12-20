export type SourceType = 'spoken' | 'seen' | 'weighed' | 'human_confirmed'
export type ConfidenceLevel = 'high' | 'medium' | 'low'
export type TrustBadge = 'Verified by Family' | 'Estimated from Video' | 'Anchored to Scale'

export interface PipelineStage {
  id: string
  label: string
  service: string
  status: 'pending' | 'running' | 'done' | 'failed'
  detail: string
}

export interface GestureAnalysis {
  hand_or_utensil: string
  fill_observation: string
  reference_comparison: string
}

export interface CalibratedQuantity {
  min: number
  max: number
  unit: string
  approx_household_equivalent?: string | null
  source: SourceType
  confidence: ConfidenceLevel
  basis?: string | null
  trust_badge?: TrustBadge
  note?: string | null
}

export interface RecipeIngredient {
  name: string
  quantity: CalibratedQuantity
  moment_id: string
  transcript_snippet: string
  start_ms: number
  end_ms: number
}

export interface RecipeStep {
  step_number: number
  step_id: string
  title: string
  instruction: string
  english_text?: string | null
  hinglish_instruction?: string | null
  hinglish_text?: string | null
  original_text?: string | null
  detected_language?: string | null
  hinglish_cue?: string | null
  english_translation?: string | null
  visual_cue_description: string
  heat_flame_level?: string | null
  sound_cue?: string | null
  moment_id: string
  transcript_snippet: string
  start_ms: number
  end_ms: number
  clip_key?: string | null
  keyframe_keys: string[]
  best_frame_index?: number
  ask_dadi_cue?: string | null
  family_note?: string | null
  trust_badge?: TrustBadge
  ingredients_used: RecipeIngredient[]
}

export interface ReferenceObject {
  name: string
  volume_ml?: number | null
  weight_g?: number | null
  frame_index: number
  notes?: string | null
  bbox_norm?: number[] | null
  expected_cm?: number | null
}

export interface RecipeLibraryItem {
  recipe_id: string
  title: string
  subtitle?: string
  cuisine?: string
  status: string
  is_demo: boolean
  created_at?: string
  moments_count: number
  ingredients_count: number
  steps_count: number
  ingredients: RecipeIngredient[]
}

export interface AnchorWeight {
  ingredient: string
  total_amount: number
  unit: string
  notes?: string | null
}

export interface PublishedRecipe {
  recipe_id: string
  title: string
  subtitle: string
  detected_language?: string
  owner_id: string
  is_demo: boolean
  status: string
  created_at: string
  updated_at: string
  reference_object?: ReferenceObject | null
  anchor_weights: AnchorWeight[]
  ingredients: RecipeIngredient[]
  steps: RecipeStep[]
  moments_count: number
  human_confirmed_count: number
}

export interface VideoExtractionSummary {
  recipe_id: string
  dish_name: string
  cuisine?: string
  cooking_method: string
  extraction_mode?: string
  source_language?: string
  detected_language?: string
  hinglish_transcript?: string
  original_transcript?: string
  duration_ms: number
  fps: number
  resolution: string
  full_transcript: string
  ingredients_mentioned: string[]
  utensils_mentioned: string[]
  cooking_stages: string[]
  vague_phrases: Array<{
    moment_id: string
    phrase: string
    spoken_text: string
    ingredient: string
    start_ms: number
  }>
  visual_cues: Array<{ moment_id: string; spoken_text: string; start_ms: number }>
  time_flame_cues: Array<{ moment_id: string; spoken_text: string; start_ms: number }>
  camera_blind_cues: Array<{
    moment_id: string
    spoken_text: string
    reason?: string | null
    start_ms: number
  }>
}

export interface CVTelemetryData {
  peak_frame_indices?: number[]
  best_frame_index?: number
  scale_calibration?: {
    px_per_cm: number
    basis: string
    reference_label: string
    reference_cm: number
    reference_px: number
    scale_uncertainty: number
    detector_backend?: string
  }
  detected_objects?: Array<{
    label: string
    confidence: number
    bbox: number[]
    diameter_or_span_px: number
    reference_cm: number
    backend: string
  }>
  hand_tracking?: {
    detected: boolean
    confidence: number
    palm_width_px: number
    pinch_aperture_px: number
    finger_curl_ratio: number
  }
  temporal_action?: {
    action_type: string
    active_pour_frames: number
    pour_duration_s: number
    downward_flow_ratio: number
    lateral_stir_ratio: number
    stream_width_px: number
    container_tilt_deg: number
    motion_summary: string
  } | null
  segmentation?: {
    frame_index: number
    ingredient_area_px: number
    skin_occlusion_ratio: number
    blur_laplacian_var: number
    roi_bbox: number[]
  }
  volumetric?: {
    gesture_proxy: string
    area_cm2: number
    equivalent_radius_cm: number
    volume_min_cm3: number
    volume_max_cm3: number
    min_grams: number
    max_grams: number
    household_equivalent: string
    cv_uncertainty_score: number
    density_source?: string
    density_range_g_cm3?: number[]
    math_summary: string
  }
  pan_state?: {
    best_frame_index: number
    sharpness_laplacian_var: number
    edge_density: number
    gloss_highlight_ratio: number
    browning_delta_e: number
    steam_haze_score?: number
    thermal_shimmer_score?: number
    sound_cue_detected?: string | null
    audio_sizzle?: {
      has_audio_signal: boolean
      acoustic_state: string
      rms_db: number
      spectral_centroid_hz: number
      high_freq_sizzle_ratio: number
      splutter_bursts_per_sec: number
      audio_cue_summary?: string | null
    } | null
    pan_summary: string
  }
}

export interface MomentAnalysisCard {
  moment: {
    moment_id: string
    recipe_id: string
    start_ms: number
    end_ms: number
    spoken_text: string
    original_text?: string | null
    hinglish_phrase?: string | null
    hinglish_text?: string | null
    english_text?: string | null
    source_language?: string | null
    detected_language?: string | null
    matched_phrase?: string | null
    ingredient_guess: string
    type: string
    is_camera_blind: boolean
    camera_blind_reason?: string | null
    keyframe_keys: string[]
    annotated_frame_key?: string | null
    clip_key?: string | null
  }
  vision: {
    moment_id: string
    spoken_phrase: string
    hinglish_phrase?: string | null
    english_translation?: string | null
    ingredient: string
    action: string
    gesture_analysis: GestureAnalysis
    quantity: {
      min: number
      max: number
      unit: string
      approx_household_equivalent?: string | null
      basis: string
    }
    visual_cue: { description: string; best_frame_index: number }
    sound_cue?: string | null
    time_cue_seconds?: number | null
    heat_flame_level?: string | null
    prep_note?: string | null
    camera_blind_cue?: string | null
    confidence: ConfidenceLevel
    evidence: string[]
    conflicts_with_speech: boolean
    speech_mismatch_reason?: string | null
    needs_human: boolean
    question_for_human?: string | null
    cv_uncertainty_score?: number | null
    cv_telemetry?: CVTelemetryData | null
  }
  cv_telemetry?: CVTelemetryData | null
  annotated_frame_key?: string | null
  gate: {
    moment_id: string
    status: 'VERIFIED' | 'NEEDS_HUMAN'
    reasons: string[]
    ask_dadi_cue: boolean
    question_for_human?: string | null
  }
  calibrated_quantity: CalibratedQuantity
  human_confirmation?: {
    moment_id: string
    confirmed_min: number
    confirmed_max: number
    unit: string
    ask_dadi_note?: string | null
    save_as_dadi_unit?: string | null
    confirmed_by: string
  } | null
  status?: string
}

export interface DemoBundle {
  recipe: PublishedRecipe
  extraction_summary: VideoExtractionSummary
  moment_analyses: MomentAnalysisCard[]
  dadi_units: Array<{
    family_id: string
    unit_name: string
    label_hi: string
    equivalent_g?: number | null
    equivalent_ml?: number | null
    calibrated_by: string
  }>
  sample_hitl_review_flow: Array<Record<string, unknown>>
  transcript: string
}

export interface PollyAudioResponse {
  recipe_id: string
  scope?: string
  lang: string
  mode: 'polly_s3' | 'polly_local' | 'gtts_local' | 'browser_tts'
  voice: string
  script: string
  ssml?: string
  cached?: boolean
  audio_key?: string
  audio_url?: string | null
}

export interface PanCheckResult {
  recipe_id: string
  step_id: string
  status: 'ready' | 'keep_cooking' | 'needs_attention' | 'unclear'
  visual_assessment: string
  guidance: string
  confidence: ConfidenceLevel
  evidence: string[]
  matched_cue: string
}
