import { useState } from 'react'
import { Camera, CheckCircle2, Flame, Loader2, X } from 'lucide-react'
import { runPanCheck, type AuthSession } from '../api'
import type { PanCheckResult, RecipeStep } from '../types'

interface Props {
  session: AuthSession
  recipeId: string
  step: RecipeStep
  onClose: () => void
}

// Tiny valid sample JPEG payload header + bytes for instant demo testing
const SAMPLE_DEMO_KADHAI_B64 = btoa('\xff\xd8\xff\xe0demo-kadhai-frame-bytes-for-pan-check')

export function PanCheckModal({ session, recipeId, step, onClose }: Props) {
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<PanCheckResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)

  async function submitImage(base64: string, fmt: string) {
    setLoading(true)
    setError(null)
    try {
      const res = await runPanCheck(session, recipeId, step.step_id, base64, fmt)
      setResult(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Pan-Check failed')
    } finally {
      setLoading(false)
    }
  }import { useRef, useState } from 'react'
import {
  Cpu,
  Eye,
  FileText,
  Film,
  Hand,
  Layers,
  MessageCircleQuestion,
  Play,
} from 'lucide-react'
import { resolveMediaUrl } from '../api'
import type { MomentAnalysisCard, VideoExtractionSummary } from '../types'

interface Props {
  summary?: VideoExtractionSummary | null
  moments: MomentAnalysisCard[]
  signedUrls?: Record<string, string>
  videoUrl?: string | null
}

type ReviewFilter = 'all' | 'high' | 'medium' | 'low' | 'review'

function needsReview(card: MomentAnalysisCard): boolean {
  return card.vision.confidence === 'low' || card.vision.conflicts_with_speech || card.moment.is_camera_blind
}

type LayerMode = 'proof' | 'raw' | 'mask'

function formatMs(ms: number): string {
  const s = Math.floor(ms / 1000)
  const mins = Math.floor(s / 60)
  const rem = s % 60
  return `${mins}:${rem.toString().padStart(2, '0')}`
}

export function AnalysisDashboard({ summary, moments, signedUrls, videoUrl }: Props) {
  const [selectedFrame, setSelectedFrame] = useState<Record<string, number>>({})
  const [layerMode, setLayerMode] = useState<Record<string, LayerMode>>({})
  const [activeMomentId, setActiveMomentId] = useState<string | null>(null)
  const [currentTimeMs, setCurrentTimeMs] = useState(0)
  const [search, setSearch] = useState('')
  const [filter, setFilter] = useState<ReviewFilter>('all')
  const masterVideoRef = useRef<HTMLVideoElement | null>(null)
  const timelineSectionRef = useRef<HTMLElement | null>(null)

  const fallbackClipUrl =
    moments.map((m) => resolveMediaUrl(m.moment.clip_key, signedUrls)).find(Boolean) || null
  const syncedPlayerUrl = videoUrl || fallbackClipUrl

  function seekToMs(ms: number, momentId?: string) {
    if (momentId) setActiveMomentId(momentId)
    setCurrentTimeMs(ms)
    if (masterVideoRef.current) {
      masterVideoRef.current.currentTime = Math.max(0, ms / 1000)
      void masterVideoRef.current.play().catch(() => {})
      timelineSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    }
  }

  const totalDurMs = Math.max(summary?.duration_ms || 0, 10000)
  const transcriptWords = (summary?.full_transcript || '').split(/\s+/).filter(Boolean)

  const query = search.trim().toLowerCase()
  const highCount = moments.filter((card) => card.vision.confidence === 'high').length
  const reviewCount = moments.filter(needsReview).length
  const visibleMoments = moments.filter((card) => {
    const matchesFilter = filter === 'all' || (filter === 'review' ? needsReview(card) : card.vision.confidence === filter)
    const matchesSearch = [card.vision.ingredient, card.vision.spoken_phrase, card.moment.spoken_text]
      .some((value) => (value || '').toLowerCase().includes(query))
    return matchesFilter && matchesSearch
  })

  function exportAnalysis() {
    // Export only review information, not signed media URLs or storage keys.
    const report = {
      dish: summary?.dish_name || 'Detected Recipe',
      totalMoments: moments.length,
      highConfidence: highCount,
      requiresReview: reviewCount,
      moments: moments.map((card) => ({
        id: card.moment.moment_id,
        startMs: card.moment.start_ms,
        endMs: card.moment.end_ms,
        ingredient: card.vision.ingredient,
        spokenPhrase: card.vision.spoken_phrase,
        confidence: card.vision.confidence,
        requiresReview: needsReview(card),
        quantity: card.calibrated_quantity,
      })),
    }
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }))
    const link = document.createElement('a')
    link.href = url
    link.download = 'andaaz-se-analysis.json'
    document.body.appendChild(link)
    link.click()
    link.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  return (
    <div className="space-y-6">
      <section className="rounded-2xl border border-[#E5C9A8] bg-[#FFFDF8] p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-lg font-bold text-[#2D211B]">AI Analysis Summary</h3>
            <p className="text-xs text-[#6B5447]">Review extracted cooking moments and model confidence.</p>
          </div>
          <button type="button" onClick={exportAnalysis} disabled={!moments.length}
            className="rounded-lg bg-[#9E3B1F] px-3 py-2 text-xs font-bold text-white disabled:opacity-50">
            Export analysis (JSON)
          </button>
        </div>
        <div className="mt-4 grid grid-cols-3 gap-2">
          {[
            { label: 'Detected moments', count: moments.length, mode: 'all' },
            { label: 'High confidence', count: highCount, mode: 'high' },
            { label: 'Needs review', count: reviewCount, mode: 'review' },
          ].map((stat) => (
            <button key={stat.mode} type="button" onClick={() => { setFilter(stat.mode as ReviewFilter); setSearch('') }}
              className="rounded-xl bg-[#F4E9DA] p-3 text-left hover:bg-amber-100">
              <span className="block text-xl font-bold text-[#9E3B1F]">{stat.count}</span>
              <span className="text-xs text-[#5B4538]">{stat.label}</span>
            </button>
          ))}
        </div>
      </section>
      {/* Interactive Video-Synced Master Player & Timeline */}
      {syncedPlayerUrl && moments.length > 0 && (
        <section
          ref={timelineSectionRef}
          className="rounded-2xl border border-[#E5C9A8] bg-[#FFFDF8] p-5 shadow-sm"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
            <div className="flex items-center gap-2">
              <Film className="h-4 w-4 text-[#9E3B1F]" />
              <h3 className="text-sm font-bold text-[#2D211B]">
                Synced Video &amp; Timeline Explorer
              </h3>
            </div>
            <span className="font-mono text-xs text-[#6B5447]">
              Playhead: {formatMs(currentTimeMs)} / {formatMs(totalDurMs)}
            </span>
          </div>

          <div className="grid gap-4 lg:grid-cols-5">
            <div className="lg:col-span-2">
              <video
                ref={masterVideoRef}
                controls
                preload="metadata"
                src={syncedPlayerUrl}
                onTimeUpdate={(e) =>
                  setCurrentTimeMs(Math.round(e.currentTarget.currentTime * 1000))
                }
                className="max-h-56 w-full rounded-xl bg-black object-contain"
              />
            </div>

            <div className="flex flex-col justify-between space-y-3 lg:col-span-3">
              <div>
                <p className="text-[11px] font-bold uppercase text-[#9E3B1F]">
                  Click any detected moment to jump playhead
                </p>
                <div className="relative mt-2 h-8 rounded-xl bg-[#EFE3D2] p-1">
                  {moments.map((m) => {
                    const leftPct = Math.min(94, Math.max(0, (m.moment.start_ms / totalDurMs) * 100))
                    const isSel = activeMomentId === m.moment.moment_id
                    return (
                      <button
                        key={m.moment.moment_id}
                        type="button"
                        onClick={() => seekToMs(m.moment.start_ms, m.moment.moment_id)}
                        title={`${m.vision.ingredient} (${formatMs(m.moment.start_ms)})`}
                        style={{ left: `${leftPct}%` }}
                        className={`absolute top-1 -translate-x-1/2 rounded-lg px-2 py-1 text-[10px] font-bold shadow-xs transition ${
                          isSel
                            ? 'z-10 bg-[#9E3B1F] text-white'
                            : 'bg-white text-[#5B4538] ring-1 ring-[#D8BE9F] hover:bg-amber-100'
                        }`}
                      >
                        {formatMs(m.moment.start_ms)}
                      </button>
                    )
                  })}
                </div>
              </div>

              {transcriptWords.length > 0 && (
                <div>
                  <p className="text-[11px] font-bold uppercase text-[#6B5447]">
                    Click any transcript word to seek video
                  </p>
                  <div className="mt-1.5 flex max-h-24 flex-wrap gap-1 overflow-y-auto rounded-xl bg-[#FBF6EE] p-2.5 ring-1 ring-[#EFE3D2]">
                    {transcriptWords.map((word, idx) => {
                      const clean = word.toLowerCase().replace(/[^a-z0-9]/g, '')
                      const matchedMoment = moments.find(
                        (m) =>
                          clean.length >= 3 &&
                          m.moment.spoken_text.toLowerCase().includes(clean)
                      )
                      const approxMs = matchedMoment
                        ? matchedMoment.moment.start_ms
                        : Math.round((idx / Math.max(transcriptWords.length, 1)) * totalDurMs)
                      const isActive =
                        Math.abs(currentTimeMs - approxMs) <= 1800 && currentTimeMs > 0
                      return (
                        <button
                          key={`${word}-${idx}`}
                          type="button"
                          onClick={() => seekToMs(approxMs, matchedMoment?.moment.moment_id)}
                          className={`rounded px-1.5 py-0.5 text-xs transition ${
                            isActive
                              ? 'bg-[#9E3B1F] font-bold text-white'
                              : matchedMoment
                              ? 'bg-amber-100/80 font-semibold text-[#9E3B1F] hover:bg-amber-200'
                              : 'text-[#4A382E] hover:bg-[#EFE3D2]'
                          }`}
                        >
                          {word}
                        </button>
                      )
                    })}
                  </div>
                </div>
              )}
            </div>
          </div>
        </section>
      )}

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
                {summary.ingredients_mentioned.map((ing, i) => {
                  const hit = moments.find((m) =>
                    m.vision.ingredient.toLowerCase().includes(ing.split(' ')[0].toLowerCase())
                  )
                  return (
                    <button
                      key={i}
                      type="button"
                      onClick={() => hit && seekToMs(hit.moment.start_ms, hit.moment.moment_id)}
                      className="rounded-lg bg-[#F4E9DA] px-2.5 py-1 text-xs font-medium hover:bg-amber-200/70"
                    >
                      {ing}
                    </button>
                  )
                })}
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
                    <button
                      type="button"
                      onClick={() => seekToMs(vp.start_ms, vp.moment_id)}
                      className="text-left hover:underline"
                    >
                      <span className="font-semibold text-[#9E3B1F]">“{vp.phrase}”</span> (
                      {vp.ingredient}) · {formatMs(vp.start_ms)}
                    </button>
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
                  <li key={`v-${i}`}>
                    <button
                      type="button"
                      onClick={() => seekToMs(vc.start_ms, vc.moment_id)}
                      className="text-left hover:underline"
                    >
                      Eye: “{vc.spoken_text}”
                    </button>
                  </li>
                ))}
                {summary.time_flame_cues.map((tc, i) => (
                  <li key={`t-${i}`}>
                    <button
                      type="button"
                      onClick={() => seekToMs(tc.start_ms, tc.moment_id)}
                      className="text-left hover:underline"
                    >
                      Flame/Time: “{tc.spoken_text}”
                    </button>
                  </li>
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
            <span className="font-bold text-[#2D211B]">Full Transcript: </span>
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
            Click any card timestamp to seek the synced video, and toggle CV overlay layers
            (Annotated Proof vs. Raw Frame vs. ROI/Mask).
          </p>
        </div>

        <div className="flex flex-wrap items-end gap-3 rounded-xl border border-[#E5C9A8] bg-[#FFFDF8] p-3">
          <label className="min-w-40 flex-1 text-xs font-semibold text-[#5B4538]">
            Search ingredients or spoken phrases
            <input type="search" value={search} onChange={(e) => setSearch(e.target.value)}
              placeholder="e.g. ghee" className="mt-1 block w-full rounded-lg border border-[#E5C9A8] bg-white p-2 text-sm" />
          </label>
          <label className="text-xs font-semibold text-[#5B4538]">
            Confidence / review
            <select value={filter} onChange={(e) => setFilter(e.target.value as ReviewFilter)}
              className="mt-1 block rounded-lg border border-[#E5C9A8] bg-white p-2 text-sm">
              <option value="all">All moments</option>
              <option value="high">High confidence</option>
              <option value="medium">Medium confidence</option>
              <option value="low">Low confidence</option>
              <option value="review">Needs review</option>
            </select>
          </label>
          <button type="button" onClick={() => { setSearch(''); setFilter('all') }}
            className="rounded-lg bg-[#F4E9DA] px-3 py-2 text-xs font-bold text-[#9E3B1F]">Reset</button>
          <p role="status" className="w-full text-xs text-[#6B5447]">Showing {visibleMoments.length} of {moments.length} moments</p>
        </div>
        {!visibleMoments.length && (
          <p className="rounded-xl border border-dashed border-[#E5C9A8] p-6 text-center text-sm text-[#6B5447]">
            {moments.length ? 'No matching moments. Try another search or reset the filters.' : 'No cooking moments have been detected yet.'}
          </p>
        )}
        <div className="grid gap-5 lg:grid-cols-2">
          {visibleMoments.map((card) => {
            const mid = card.moment.moment_id
            const isHighlighted =
              activeMomentId === mid ||
              card.vision.confidence === 'low' ||
              card.vision.conflicts_with_speech ||
              card.moment.is_camera_blind ||
              card.moment.type === 'quantity'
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
            const activeRawUrl = resolveMediaUrl(
              card.moment.keyframe_keys[activeFrameIdx],
              signedUrls
            )
            const mode: LayerMode = layerMode[mid] || (annotatedUrl ? 'proof' : 'raw')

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
                  <button
                    type="button"
                    onClick={() => seekToMs(card.moment.start_ms, mid)}
                    className="inline-flex items-center gap-1 rounded-lg bg-[#F4E9DA] px-2.5 py-1 font-mono text-xs font-bold text-[#9E3B1F] hover:bg-amber-200/70"
                  >
                    <Play className="h-3 w-3" />
                    {mid} · {formatMs(card.moment.start_ms)}–{formatMs(card.moment.end_ms)}
                  </button>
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
                {(card.vision.english_translation || card.vision.heat_flame_level) && (
                  <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-[#5B4538]">
                    {card.vision.english_translation &&
                      card.vision.english_translation !== card.vision.spoken_phrase && (
                        <span>Translation: “{card.vision.english_translation}”</span>
                      )}
                    {card.vision.heat_flame_level && (
                      <span className="rounded-md bg-orange-100 px-2 py-0.5 text-[10px] font-bold text-orange-900">
                        {card.vision.heat_flame_level}
                      </span>
                    )}
                  </div>
                )}

                {/* CV Visual Proof Explorer with Overlay Layer Toggles */}
                {(annotatedUrl || activeRawUrl || clipUrl || card.moment.keyframe_keys.length > 0) && (
                  <div className="mt-3 space-y-2.5 rounded-xl border border-[#EFE3D2] bg-[#FBF6EE] p-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-[#5B4538]">
                        <Layers className="h-3.5 w-3.5 text-[#9E3B1F]" />
                        Overlay Layer:
                      </span>
                      <div className="inline-flex rounded-lg bg-white p-0.5 ring-1 ring-[#DEC9B2]">
                        {(['proof', 'raw', 'mask'] as LayerMode[]).map((m) => (
                          <button
                            key={m}
                            type="button"
                            onClick={() => setLayerMode((prev) => ({ ...prev, [mid]: m }))}
                            className={`rounded-md px-2 py-0.5 text-[10px] font-bold transition ${
                              mode === m
                                ? 'bg-[#9E3B1F] text-white'
                                : 'text-[#5B4538] hover:bg-[#FBF6EE]'
                            }`}
                          >
                            {m === 'proof'
                              ? 'Landmarks + Mask'
                              : m === 'raw'
                              ? 'Raw Frame'
                              : 'ROI Telemetry'}
                          </button>
                        ))}
                      </div>
                    </div>

                    {mode === 'proof' && annotatedUrl ? (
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
                        <img loading="lazy" decoding="async"
                          src={annotatedUrl}
                          alt={`${mid} CV visual proof`}
                          className="h-44 w-full rounded-lg border border-[#E2CBB2] bg-black object-contain"
                        />
                      </div>
                    ) : activeRawUrl ? (
                      <div className="relative overflow-hidden rounded-lg border border-[#E2CBB2] bg-black">
                        <img loading="lazy" decoding="async"
                          src={activeRawUrl}
                          alt={`${mid} frame ${activeFrameIdx + 1}`}
                          className="h-44 w-full object-contain"
                        />
                        {mode === 'mask' && cv && (
                          <div className="pointer-events-none absolute inset-x-2 bottom-2 flex flex-wrap gap-1 rounded-lg bg-black/75 p-2 font-mono text-[10px] text-white backdrop-blur-xs">
                            <span className="text-emerald-300">
                              ROI Area: {cv.segmentation?.ingredient_area_px ?? 0}px (
                              {cv.volumetric?.area_cm2 ?? 0}cm²)
                            </span>
                            {cv.hand_tracking?.detected && (
                              <span className="text-sky-300">
                                · 21-pt Palm: {cv.hand_tracking.palm_width_px}px
                              </span>
                            )}
                            {cv.detected_objects?.length ? (
                              <span className="text-amber-300">
                                · Objects: {cv.detected_objects.map((o) => o.label).join(', ')}
                              </span>
                            ) : null}
                          </div>
                        )}
                      </div>
                    ) : null}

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
                              onClick={() => {
                                setSelectedFrame((prev) => ({ ...prev, [mid]: idx }))
                                if (mode === 'proof') {
                                  setLayerMode((prev) => ({ ...prev, [mid]: 'raw' }))
                                }
                              }}
                              className={`overflow-hidden rounded-lg border-2 ${
                                activeFrameIdx === idx
                                  ? 'border-[#9E3B1F]'
                                  : 'border-transparent'
                              }`}
                            >
                              <img loading="lazy" decoding="async"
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
                      <div className="mt-1.5 flex flex-wrap gap-1.5 border-t border-amber-200/60 pt-1">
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


  function handleFileChange(file: File | undefined) {
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      const dataUrl = String(reader.result || '')
      setPreviewUrl(dataUrl)
      const commaIdx = dataUrl.indexOf(',')
      const base64 = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : dataUrl
      const fmt = file.type.includes('png') ? 'png' : 'jpeg'
      void submitImage(base64, fmt)
    }
    reader.readAsDataURL(file)
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#231915]/55 p-4 backdrop-blur-xs">
      <div className="w-full max-w-lg rounded-2xl border border-[#E8DDD0] bg-white p-6 shadow-xl">
        <div className="flex items-start justify-between gap-3">
          <div>
            <span className="text-xs font-bold uppercase tracking-wide text-[#A83B1E]">
              Live Cook-Along Pan-Check · Step {step.step_number}
            </span>
            <h3 className="mt-1 text-lg font-extrabold text-[#231915]">{step.title}</h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[#6D594D] hover:bg-[#FAF6F0]"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mt-3 rounded-xl border border-[#EFE6DA] bg-[#FAF6F0] p-3 text-xs text-[#6D594D]">
          <span className="font-bold text-[#231915]">Target cue: </span>
          {step.visual_cue_description}
        </div>

        <div className="mt-4 flex flex-wrap gap-2">
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-[#A83B1E] px-4 py-2 text-xs font-bold text-white hover:bg-[#8E3016]">
            <Camera className="h-4 w-4" />
            Upload Pan Photo
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleFileChange(e.target.files?.[0])}
            />
          </label>
          <button
            type="button"
            onClick={() => void submitImage(SAMPLE_DEMO_KADHAI_B64, 'jpeg')}
            className="inline-flex items-center gap-2 rounded-xl border border-[#E2D5C5] bg-white px-4 py-2 text-xs font-semibold text-[#231915] hover:bg-[#FAF6F0]"
          >
            <Flame className="h-4 w-4 text-amber-600" />
            Test Sample Pan Snap
          </button>
        </div>

        {previewUrl && (
          <img
            src={previewUrl}
            alt="Your kadhai"
            className="mt-4 h-40 w-full rounded-xl object-cover ring-1 ring-[#E5D4C0]"
          />
        )}

        {loading && (
          <div className="mt-4 flex items-center gap-2 text-sm text-[#6B5447]">
            <Loader2 className="h-4 w-4 animate-spin text-[#9E3B1F]" />
            Comparing your pan texture &amp; colour against Dadi&apos;s visual cue...
          </div>
        )}

        {error && (
          <div className="mt-4 rounded-xl bg-red-50 p-3 text-sm text-red-800 ring-1 ring-red-200">
            {error}
          </div>
        )}

        {result && (
          <div className="mt-4 rounded-xl border border-[#E2CBB2] bg-white p-4">
            <div className="flex items-center justify-between">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-bold uppercase ${
                  result.status === 'ready'
                    ? 'bg-emerald-100 text-emerald-900'
                    : result.status === 'keep_cooking'
                    ? 'bg-amber-100 text-amber-900'
                    : 'bg-stone-100 text-stone-800'
                }`}
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                {result.status.replace('_', ' ')}
              </span>
              <span className="text-xs text-[#6B5447]">Confidence: {result.confidence}</span>
            </div>
            <p className="mt-2 text-sm font-medium text-[#2D211B]">{result.visual_assessment}</p>
            <p className="mt-1 text-sm text-[#9E3B1F]">{result.guidance}</p>
            <ul className="mt-2 list-disc pl-5 text-xs text-[#6B5447]">
              {result.evidence.map((ev, i) => (
                <li key={i}>{ev}</li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </div>
  )
}
