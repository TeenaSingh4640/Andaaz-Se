import { useState } from 'react'
import {
  Cpu,
  Eye,
  FileText,
  Film,
  Hand,
  MessageCircleQuestion,
} from 'lucide-react'
import { resolveMediaUrl } from '../api'
import type { MomentAnalysisCard, VideoExtractionSummary } from '../types'

interface Props {
  summary?: VideoExtractionSummary | null
  moments: MomentAnalysisCard[]
  signedUrls?: Record<string, string>
}

function formatMs(ms: number): string {
  const s = Math.floor(ms / 1000)
  const mins = Math.floor(s / 60)
  const rem = s % 60
  return `${mins}:${rem.toString().padStart(2, '0')}`
}

export function AnalysisDashboard({ summary, moments, signedUrls }: Props) {
  const [selectedFrame, setSelectedFrame] = useState<Record<string, number>>({})

  return (
    <div className="space-y-6">
      {/* Stage A — Extracted Overview Card */}
      {summary && (
        <section className="rounded-2xl border border-[#E5C9A8] bg-[#FFFDF8] p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#EFE3D2] pb-3">
            <div className="flex items-center gap-2">
              <FileText className="h-5 w-5 text-[#9E3B1F]" />
              <div>
                <h3 className="text-lg font-bold text-[#2D211B]">
                  What We Are Cooking: {summary.dish_name || 'Detected Recipe'}
                </h3>
                <p className="text-xs text-[#6B5447]">
                  {summary.cooking_method ? `${summary.cooking_method} · ` : ''}
                  {(summary.duration_ms / 1000).toFixed(1)}s · {summary.resolution} ·{' '}
                  {summary.fps} fps
                </p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {summary.cuisine && (
                <span className="rounded-full bg-[#EFE3D2] px-3 py-1 text-xs font-semibold text-[#5B4538]">
                  {summary.cuisine}
                </span>
              )}
              {summary.extraction_mode && (
                <span className="rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-800">
                  {summary.extraction_mode === 'bedrock_multimodal'
                    ? 'Bedrock Multimodal'
                    : 'Open-Ended CV + ASR'}
                </span>
              )}
              <span className="rounded-full bg-[#F4E9DA] px-3 py-1 text-xs font-semibold text-[#5B4538]">
                {summary.vague_phrases.length} vague phrases ·{' '}
                {summary.camera_blind_cues.length} sensory cues
              </span>
            </div>
          </div>

          <div className="mt-4 grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <div>
              <p className="text-xs font-bold uppercase text-[#9E3B1F]">Ingredients Detected</p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {summary.ingredients_mentioned.map((ing, i) => (
                  <span
                    key={i}
                    className="rounded-lg bg-[#F4E9DA] px-2.5 py-1 text-xs font-medium"
                  >
                    {ing}
                  </span>
                ))}
              </div>
            </div>

            <div>
              <p className="text-xs font-bold uppercase text-[#9E3B1F]">Utensils &amp; Stages</p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {summary.utensils_mentioned.map((ut, i) => (
                  <span
                    key={i}
                    className="rounded-lg bg-stone-100 px-2.5 py-1 text-xs font-medium"
                  >
                    {ut}
                  </span>
                ))}
              </div>
              <p className="mt-2 text-xs text-[#6B5447]">
                {summary.cooking_stages.join(' → ')}
              </p>
            </div>

            <div>
              <p className="text-xs font-bold uppercase text-[#9E3B1F]">Vague Phrases Found</p>
              <ul className="mt-2 space-y-1 text-xs text-[#3E2F27]">
                {summary.vague_phrases.map((vp, i) => (
                  <li key={i}>
                    <span className="font-semibold text-[#9E3B1F]">“{vp.phrase}”</span> (
                    {vp.ingredient}) · {formatMs(vp.start_ms)}
                  </li>
                ))}
              </ul>
            </div>

            <div>
              <p className="text-xs font-bold uppercase text-[#9E3B1F]">
                Visual, Time &amp; Sensory Cues
              </p>
              <ul className="mt-2 space-y-1 text-xs text-[#3E2F27]">
                {summary.visual_cues.map((vc, i) => (
                  <li key={`v-${i}`}>Eye: “{vc.spoken_text}”</li>
                ))}
                {summary.time_flame_cues.map((tc, i) => (
                  <li key={`t-${i}`}>Flame/Time: “{tc.spoken_text}”</li>
                ))}
                {summary.camera_blind_cues.map((cb, i) => (
                  <li key={`c-${i}`} className="font-semibold text-amber-800">
                    Ask Dadi: “{cb.spoken_text}”
                  </li>
                ))}
              </ul>
            </div>
          </div>

          <div className="mt-4 rounded-xl bg-[#FBF6EE] p-3 text-xs text-[#5B4538] ring-1 ring-[#EFE3D2]">
            <span className="font-bold text-[#2D211B]">Timestamped Hinglish Transcript: </span>
            {summary.full_transcript}
          </div>
        </section>
      )}

      {/* Stage B — Moment-by-Moment Multimodal CV Analysis */}
      <section className="space-y-4">
        <div>
          <h3 className="text-lg font-bold text-[#2D211B]">
            Deep Moment-by-Moment Multimodal Analysis
          </h3>
          <p className="text-xs text-[#6B5447]">
            Synchronized keyframes, CV segmentation proof, gesture breakdown, calibrated quantity
            ranges, and confidence scores.
          </p>
        </div>

        <div className="grid gap-5 lg:grid-cols-2">
          {moments.map((card) => {
            const mid = card.moment.moment_id
            const isHighlighted =
              card.moment.spoken_text.toLowerCase().includes('mutthi') ||
              card.moment.is_camera_blind
            const clipUrl = resolveMediaUrl(card.moment.clip_key, signedUrls)
            const annotatedKey = card.annotated_frame_key || card.moment.annotated_frame_key
            const annotatedUrl = resolveMediaUrl(annotatedKey, signedUrls)
            const cv = card.cv_telemetry || card.vision.cv_telemetry
            const activeFrameIdx =
              selectedFrame[mid] ??
              Math.min(
                card.vision.visual_cue.best_frame_index,
                Math.max(card.moment.keyframe_keys.length - 1, 0)
              )

            return (
              <article
                key={mid}
                className={`rounded-2xl border p-5 shadow-sm transition ${
                  isHighlighted
                    ? 'border-[#D98245] bg-[#FFFDF8] ring-1 ring-[#F2C39B]'
                    : 'border-[#E5C9A8] bg-[#FFFDF8]'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-xs font-bold text-[#9E3B1F]">
                    {mid} · {formatMs(card.moment.start_ms)}–{formatMs(card.moment.end_ms)}
                  </span>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                        card.vision.confidence === 'high'
                          ? 'bg-emerald-100 text-emerald-900'
                          : card.vision.confidence === 'medium'
                          ? 'bg-amber-100 text-amber-900'
                          : 'bg-rose-100 text-rose-900'
                      }`}
                    >
                      {card.vision.confidence} confidence
                    </span>
                    {card.moment.is_camera_blind && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-0.5 text-[11px] font-bold text-amber-900">
                        <MessageCircleQuestion className="h-3 w-3" />
                        Ask Dadi
                      </span>
                    )}
                    {card.vision.conflicts_with_speech && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-rose-100 px-2.5 py-0.5 text-[11px] font-bold text-rose-900">
                        Speech vs Video Mismatch
                      </span>
                    )}
                  </div>
                </div>

                {card.vision.conflicts_with_speech && card.vision.speech_mismatch_reason && (
                  <p className="mt-2 rounded-lg bg-rose-50 px-3 py-1.5 text-xs font-medium text-rose-900 ring-1 ring-rose-200">
                    ⚠ {card.vision.speech_mismatch_reason}
                  </p>
                )}

                <h4 className="mt-2 text-base font-bold text-[#2D211B]">
                  “{card.vision.spoken_phrase}”{' '}
                  <span className="text-sm font-medium text-[#6B5447]">
                    → {card.vision.ingredient}
                  </span>
                </h4>

                {/* CV Visual Proof Explorer: Annotated Proof + Keyframes + Clip */}
                {(annotatedUrl || clipUrl || card.moment.keyframe_keys.length > 0) && (
                  <div className="mt-3 space-y-2.5 rounded-xl border border-[#EFE3D2] bg-[#FBF6EE] p-3">
                    {annotatedUrl && (
                      <div>
                        <div className="mb-1 flex items-center justify-between text-[11px] font-semibold text-[#5B4538]">
                          <span className="inline-flex items-center gap-1">
                            <Cpu className="h-3.5 w-3.5 text-[#9E3B1F]" />
                            CV Visual Proof (ROI · Contour · Scale Bar)
                          </span>
                          {cv?.scale_calibration && (
                            <span className="font-mono text-[10px] text-[#9E3B1F]">
                              {cv.scale_calibration.px_per_cm} px/cm ({cv.scale_calibration.basis})
                            </span>
                          )}
                        </div>
                        <img
                          src={annotatedUrl}
                          alt={`${mid} CV visual proof`}
                          className="h-44 w-full rounded-lg border border-[#E2CBB2] bg-black object-contain"
                        />
                      </div>
                    )}
                    {clipUrl && (
                      <div>
                        <div className="mb-1 flex items-center gap-1 text-[11px] font-semibold text-[#6B5447]">
                          <Film className="h-3.5 w-3.5 text-[#9E3B1F]" />
                          Synchronized 6-second moment clip
                        </div>
                        <video
                          controls
                          preload="metadata"
                          src={clipUrl}
                          className="h-36 w-full rounded-lg bg-black object-cover"
                        />
                      </div>
                    )}
                    {card.moment.keyframe_keys.length > 0 && (
                      <div className="grid grid-cols-4 gap-1.5">
                        {card.moment.keyframe_keys.map((fk, idx) => {
                          const url = resolveMediaUrl(fk, signedUrls)
                          if (!url) return null
                          return (
                            <button
                              key={fk}
                              type="button"
                              onClick={() =>
                                setSelectedFrame((prev) => ({ ...prev, [mid]: idx }))
                              }
                              className={`overflow-hidden rounded-lg border-2 ${
                                activeFrameIdx === idx
                                  ? 'border-[#9E3B1F]'
                                  : 'border-transparent'
                              }`}
                            >
                              <img
                                src={url}
                                alt={`${mid} frame ${idx + 1}`}
                                className="h-14 w-full object-cover"
                              />
                            </button>
                          )
                        })}
                      </div>
                    )}
                  </div>
                )}

                {/* Quantitative CV Telemetry Math */}
                {cv?.volumetric && (
                  <div className="mt-3 rounded-xl border border-amber-200/80 bg-amber-50/50 p-3 text-[11px] text-[#3E2F27]">
                    <div className="flex flex-wrap items-center justify-between gap-2 font-bold text-[#9E3B1F]">
                      <span>CV Volumetric &amp; Density Telemetry</span>
                      <span className="font-mono">
                        Uncertainty: {Math.round((cv.volumetric.cv_uncertainty_score || 0) * 100)}%
                      </span>
                    </div>
                    <p className="mt-1 font-mono text-[11px] text-[#2D211B]">
                      {cv.volumetric.math_summary}
                    </p>
                    {cv.segmentation && (
                      <p className="mt-0.5 text-[#6B5447]">
                        Mask: {cv.segmentation.ingredient_area_px} px ({cv.volumetric.area_cm2} cm²) ·
                        Sharpness: {cv.segmentation.blur_laplacian_var} · Hand landmarks:{' '}
                        {cv.hand_tracking?.detected ? 'Locked (21 pts)' : 'Utensil/ROI anchor'}
                      </p>
                    )}
                    {(cv.detected_objects?.length || cv.temporal_action || cv.pan_state?.sound_cue_detected) && (
                      <div className="mt-1.5 flex flex-wrap gap-1.5 pt-1 border-t border-amber-200/60">
                        {cv.detected_objects?.slice(0, 3).map((obj, idx) => (
                          <span
                            key={idx}
                            className="rounded-md bg-sky-100 px-2 py-0.5 font-mono text-[10px] font-semibold text-sky-900"
                          >
                            {obj.label} ({obj.reference_cm}cm)
                          </span>
                        ))}
                        {cv.temporal_action && (
                          <span className="rounded-md bg-indigo-100 px-2 py-0.5 font-mono text-[10px] font-semibold text-indigo-900">
                            {cv.temporal_action.action_type}
                            {cv.temporal_action.pour_duration_s > 0
                              ? ` · Δt=${cv.temporal_action.pour_duration_s}s`
                              : ''}
                            {cv.temporal_action.container_tilt_deg > 0
                              ? ` · tilt ${cv.temporal_action.container_tilt_deg}°`
                              : ''}
                          </span>
                        )}
                        {cv.pan_state?.sound_cue_detected && (
                          <span className="rounded-md bg-rose-100 px-2 py-0.5 text-[10px] font-semibold text-rose-900">
                            Audio-Visual: {cv.pan_state.sound_cue_detected}
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                )}

                {/* Gesture & Hand/Utensil Analysis */}
                <div className="mt-3 rounded-xl bg-[#FBF6EE] p-3 text-xs ring-1 ring-[#EFE3D2]">
                  <div className="flex items-center gap-1.5 font-bold text-[#9E3B1F]">
                    <Hand className="h-3.5 w-3.5" />
                    Gesture &amp; Utensil Breakdown
                  </div>
                  <p className="mt-1 text-[#2D211B]">
                    <span className="font-semibold">Motion:</span>{' '}
                    {card.vision.gesture_analysis.hand_or_utensil}
                  </p>
                  <p className="mt-0.5 text-[#3E2F27]">
                    <span className="font-semibold">Fill:</span>{' '}
                    {card.vision.gesture_analysis.fill_observation}
                  </p>
                  <p className="mt-0.5 text-[#6B5447]">
                    <span className="font-semibold">Scale check:</span>{' '}
                    {card.vision.gesture_analysis.reference_comparison}
                  </p>
                </div>

                {/* Quantity Range + Visual Cue + Evidence */}
                <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#EFE3D2] bg-white px-3 py-2 text-xs">
                  <div>
                    <span className="font-semibold text-[#6B5447]">Range: </span>
                    <span className="font-mono font-bold text-[#9E3B1F]">
                      {card.calibrated_quantity.min}–{card.calibrated_quantity.max}{' '}
                      {card.calibrated_quantity.unit}
                    </span>
                    {card.vision.quantity.approx_household_equivalent && (
                      <span className="ml-1.5 text-[#5B4538]">
                        ({card.vision.quantity.approx_household_equivalent})
                      </span>
                    )}
                  </div>
                  <span className="rounded-md bg-[#F4E9DA] px-2 py-0.5 font-semibold text-[#5B4538]">
                    basis: {card.vision.quantity.basis}
                  </span>
                </div>

                <div className="mt-2.5 text-xs text-[#4A382E]">
                  <p className="flex items-start gap-1.5">
                    <Eye className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#9E3B1F]" />
                    <span>{card.vision.visual_cue.description}</span>
                  </p>
                  <ul className="mt-1.5 list-disc pl-5 text-[11px] text-[#6B5447]">
                    {card.vision.evidence.map((ev, i) => (
                      <li key={i}>{ev}</li>
                    ))}
                  </ul>
                </div>
              </article>
            )
          })}
        </div>
      </section>
    </div>
  )
}
