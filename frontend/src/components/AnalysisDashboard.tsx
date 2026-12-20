import { useRef, useState } from 'react'
import {
  AlertTriangle,
  ArrowDown,
  ChevronDown,
  ChevronUp,
  Cpu,
  Film,
  Flame,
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

type LayerMode = 'proof' | 'raw' | 'mask'
type TextViewMode = 'hinglish' | 'english' | 'original'

function formatMs(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000))
  const mins = Math.floor(s / 60)
  const rem = s % 60
  return `${mins}:${rem.toString().padStart(2, '0')}`
}

export function AnalysisDashboard({ summary, moments, signedUrls, videoUrl }: Props) {
  const [textView, setTextView] = useState<TextViewMode>('hinglish')
  const [selectedFrame, setSelectedFrame] = useState<Record<string, number>>({})
  const [layerMode, setLayerMode] = useState<Record<string, LayerMode>>({})
  const [openClips, setOpenClips] = useState<Record<string, boolean>>({})
  const [expandedTelemetry, setExpandedTelemetry] = useState<Record<string, boolean>>({})
  const [activeMomentId, setActiveMomentId] = useState<string | null>(
    moments[0]?.moment.moment_id || null
  )
  const [currentTimeMs, setCurrentTimeMs] = useState(0)
  const masterVideoRef = useRef<HTMLVideoElement | null>(null)

  const fallbackClipUrl =
    moments.map((m) => resolveMediaUrl(m.moment.clip_key, signedUrls)).find(Boolean) || null
  const syncedPlayerUrl = videoUrl || fallbackClipUrl

  function seekToMs(ms: number, momentId?: string) {
    if (momentId) setActiveMomentId(momentId)
    setCurrentTimeMs(ms)
    if (masterVideoRef.current) {
      masterVideoRef.current.currentTime = Math.max(0, ms / 1000)
      void masterVideoRef.current.play().catch(() => {})
    }
  }

  function jumpToGroundedRecipe() {
    document.getElementById('grounded-recipe-section')?.scrollIntoView({ behavior: 'smooth' })
  }

  const totalDurMs = Math.max(summary?.duration_ms || 0, 10000)
  const playheadPct = Math.min(100, Math.max(0, (currentTimeMs / totalDurMs) * 100))

  return (
    <div className="space-y-6">
      {/* Top Overview Strip matching Stitch Screen 3 */}
      {summary && (
        <section className="rounded-2xl border border-[#E8DDD0] bg-white p-5 shadow-[0_4px_20px_rgb(35,25,21,0.03)]">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-xl font-extrabold tracking-tight text-[#231915] sm:text-2xl">
                  {summary.dish_name || 'Analyzed Culinary Video'}
                </h2>
                {summary.cuisine && (
                  <span className="rounded-full border border-[#E8DDD0] bg-[#FAF6F0] px-2.5 py-0.5 text-[11px] font-semibold text-[#6D594D]">
                    {summary.cuisine}
                  </span>
                )}
                {(summary.detected_language || summary.source_language) &&
                  (summary.detected_language || summary.source_language) !== 'auto' && (
                    <span className="rounded-full border border-emerald-200 bg-[#EDF7F2] px-2.5 py-0.5 text-[11px] font-semibold text-[#1F6E52]">
                      Detected: {summary.detected_language || summary.source_language} → Converted to Hinglish
                    </span>
                  )}
                <span className="rounded-full bg-[#FDF3EF] px-2.5 py-0.5 text-[11px] font-bold text-[#A83B1E]">
                  {summary.extraction_mode === 'bedrock_multimodal'
                    ? 'Bedrock Multimodal'
                    : 'Full-Timeline CV'}
                </span>
              </div>
              {summary.cooking_method && (
                <p className="mt-1.5 text-xs leading-relaxed text-[#6D594D]">
                  {summary.cooking_method}
                </p>
              )}

              <div className="mt-3 flex flex-wrap items-center gap-1.5 text-[11px]">
                {summary.ingredients_mentioned.length > 0 && (
                  <>
                    <span className="mr-1 font-semibold text-[#6D594D]">Ingredients:</span>
                    {summary.ingredients_mentioned.slice(0, 8).map((ing, i) => {
                      const hit = moments.find((m) =>
                        m.vision.ingredient.toLowerCase().includes(ing.split(' ')[0].toLowerCase())
                      )
                      return (
                        <button
                          key={`ing-${i}`}
                          type="button"
                          onClick={() => hit && seekToMs(hit.moment.start_ms, hit.moment.moment_id)}
                          className="rounded-md bg-[#FAF6F0] px-2 py-0.5 font-medium text-[#231915] ring-1 ring-[#E8DDD0] transition hover:ring-[#A83B1E]/50"
                        >
                          {ing}
                        </button>
                      )
                    })}
                  </>
                )}

                {summary.utensils_mentioned.length > 0 && (
                  <>
                    <span className="ml-2 mr-1 font-semibold text-[#6D594D]">Utensils:</span>
                    {summary.utensils_mentioned.slice(0, 5).map((ut, i) => (
                      <span
                        key={`ut-${i}`}
                        className="rounded-md bg-sky-50 px-2 py-0.5 font-semibold text-sky-900 ring-1 ring-sky-200/80"
                      >
                        {ut}
                      </span>
                    ))}
                  </>
                )}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div
                role="group"
                aria-label="Transcript language display mode"
                className="inline-flex rounded-xl bg-[#FAF6F0] p-1 ring-1 ring-[#E8DDD0]"
              >
                {(
                  [
                    ['hinglish', 'Hinglish'],
                    ['english', 'English'],
                    ['original', 'Original'],
                  ] as const
                ).map(([modeKey, label]) => (
                  <button
                    key={modeKey}
                    type="button"
                    onClick={() => setTextView(modeKey)}
                    className={`rounded-lg px-2.5 py-1 text-xs font-bold transition ${
                      textView === modeKey
                        ? 'bg-white text-[#A83B1E] shadow-2xs ring-1 ring-[#E8DDD0]'
                        : 'text-[#6D594D] hover:text-[#231915]'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={jumpToGroundedRecipe}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-[#A83B1E] px-4 py-2 text-xs font-bold text-white shadow-xs transition hover:bg-[#8E3016]"
              >
                Open Grounded Recipe
                <ArrowDown className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </section>
      )}

      {/* Calm 2-Column Split Sticky Workspace */}
      <div className="grid items-start gap-6 lg:grid-cols-12">
        {/* Left Sticky Column (42%): Synced Video Player + Clickable Transcript */}
        <aside className="space-y-4 lg:sticky lg:top-20 lg:col-span-5">
          {syncedPlayerUrl && (
            <div className="rounded-2xl border border-[#E8DDD0] bg-white p-3.5 shadow-[0_4px_20px_rgb(35,25,21,0.03)]">
              <div className="relative overflow-hidden rounded-xl bg-[#14100E]">
                <video
                  ref={masterVideoRef}
                  controls
                  preload="metadata"
                  src={syncedPlayerUrl}
                  onTimeUpdate={(e) =>
                    setCurrentTimeMs(Math.round(e.currentTarget.currentTime * 1000))
                  }
                  className="aspect-video w-full object-contain"
                />
              </div>

              {/* Clean Interactive Moment Dots Track */}
              <div className="mt-3 px-1">
                <div className="relative h-2.5 rounded-full bg-[#EFE6DA]">
                  <div
                    className="h-full rounded-full bg-[#A83B1E]/40 transition-all duration-150"
                    style={{ width: `${playheadPct}%` }}
                  />
                  {moments.map((m) => {
                    const leftPct = Math.min(97, Math.max(3, (m.moment.start_ms / totalDurMs) * 100))
                    const isSel = activeMomentId === m.moment.moment_id
                    const dotColor = m.vision.conflicts_with_speech
                      ? 'bg-rose-600'
                      : m.moment.is_camera_blind || m.vision.confidence === 'low'
                      ? 'bg-amber-500'
                      : 'bg-[#1F6E52]'
                    return (
                      <button
                        key={m.moment.moment_id}
                        type="button"
                        onClick={() => seekToMs(m.moment.start_ms, m.moment.moment_id)}
                        title={`${formatMs(m.moment.start_ms)} · ${m.vision.ingredient}`}
                        style={{ left: `${leftPct}%` }}
                        className={`absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white transition ${
                          isSel ? 'h-4 w-4 scale-110 ring-2 ring-[#A83B1E]/40' : 'h-3 w-3 hover:scale-125'
                        } ${dotColor}`}
                      />
                    )
                  })}
                </div>
                <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] font-medium text-[#6D594D]">
                  <span>{formatMs(currentTimeMs)}</span>
                  <span>{formatMs(totalDurMs)}</span>
                </div>
              </div>
            </div>
          )}

          {/* Clean Synced Transcript Box */}
          <div className="rounded-2xl border border-[#E8DDD0] bg-white p-4 shadow-[0_4px_20px_rgb(35,25,21,0.03)]">
            <div className="flex items-center justify-between pb-2.5">
              <h3 className="text-xs font-extrabold uppercase tracking-wider text-[#231915]">
                Synced Transcript
              </h3>
              <span className="text-[11px] font-medium text-[#6D594D]">Click phrase to seek</span>
            </div>

            {moments.length > 0 ? (
              <div className="max-h-72 space-y-1.5 overflow-y-auto pr-1">
                {moments.map((m) => {
                  const mid = m.moment.moment_id
                  const isActive =
                    activeMomentId === mid ||
                    (currentTimeMs > 0 &&
                      currentTimeMs >= m.moment.start_ms &&
                      currentTimeMs <= m.moment.end_ms + 800)
                  return (
                    <button
                      key={`tr-${mid}`}
                      type="button"
                      onClick={() => seekToMs(m.moment.start_ms, mid)}
                      className={`flex w-full items-start gap-2.5 rounded-xl border px-3 py-2 text-left text-xs transition ${
                        isActive
                          ? 'border-[#E7B5A5] bg-[#FDF3EF] text-[#231915]'
                          : 'border-transparent bg-[#FAF6F0]/70 text-[#6D594D] hover:border-[#E8DDD0] hover:text-[#231915]'
                      }`}
                    >
                      <span
                        className={`mt-0.5 shrink-0 font-mono text-[11px] font-bold ${
                          isActive ? 'text-[#A83B1E]' : 'text-[#6D594D]'
                        }`}
                      >
                        {formatMs(m.moment.start_ms)}
                      </span>
                      <div className="min-w-0 flex-1">
                        {(() => {
                          const hTxt =
                            m.moment.hinglish_text ||
                            m.moment.hinglish_phrase ||
                            m.vision.hinglish_phrase ||
                            m.moment.spoken_text
                          const eTxt =
                            m.moment.english_text ||
                            m.vision.english_translation ||
                            hTxt
                          const oTxt = m.moment.original_text || m.moment.spoken_text
                          const primaryLine =
                            textView === 'english' ? eTxt : textView === 'original' ? oTxt : hTxt
                          return (
                            <>
                              <span className="line-clamp-2 font-medium text-[#231915]">
                                “{primaryLine}”
                              </span>
                              {textView === 'hinglish' && oTxt !== hTxt && (
                                <span className="mt-0.5 block truncate text-[10px] text-[#8B7364]">
                                  Original: {oTxt}
                                </span>
                              )}
                            </>
                          )
                        })()}
                      </div>
                    </button>
                  )
                })}
              </div>
            ) : (
              <p className="rounded-xl bg-[#FAF6F0] p-3 text-xs text-[#6D594D]">
                {(textView === 'original'
                  ? summary?.original_transcript || summary?.full_transcript
                  : summary?.hinglish_transcript || summary?.full_transcript) ||
                  'No spoken audio transcript recorded; visual timeline analyzed directly.'}
              </p>
            )}
          </div>
        </aside>

        {/* Right Scrollable Column (58%): Calm Moment Cards with Progressive Disclosure */}
        <div className="space-y-4 lg:col-span-7">
          {moments.map((card) => {
            const mid = card.moment.moment_id
            const isSelected = activeMomentId === mid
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
            const showClip = Boolean(openClips[mid])
            const showTech = Boolean(expandedTelemetry[mid])

            const confPill =
              card.vision.confidence === 'high'
                ? 'bg-[#EDF7F2] text-[#1F6E52]'
                : card.vision.confidence === 'medium'
                ? 'bg-amber-50 text-amber-900 ring-1 ring-amber-200/80'
                : 'bg-rose-50 text-rose-900 ring-1 ring-rose-200'

            const isWarnCard =
              card.moment.is_camera_blind ||
              card.vision.conflicts_with_speech ||
              card.vision.confidence === 'low'

            return (
              <article
                key={mid}
                onClick={() => setActiveMomentId(mid)}
                className={`rounded-2xl border bg-white p-5 transition ${
                  isSelected
                    ? 'border-[#A83B1E]/60 shadow-[0_6px_28px_rgb(168,59,30,0.08)]'
                    : 'border-[#E8DDD0] shadow-[0_4px_16px_rgb(35,25,21,0.02)] hover:border-[#DFD1C1]'
                }`}
              >
                {/* Header: Timestamp + Confidence / Flag Pills */}
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation()
                      seekToMs(card.moment.start_ms, mid)
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#FAF6F0] px-2.5 py-1 font-mono text-[11px] font-bold text-[#6D594D] ring-1 ring-[#E8DDD0] transition hover:text-[#A83B1E]"
                  >
                    <Play className="h-2.5 w-2.5 fill-current" />
                    {formatMs(card.moment.start_ms)}–{formatMs(card.moment.end_ms)}
                  </button>

                  <div className="flex flex-wrap items-center gap-1.5">
                    {card.vision.conflicts_with_speech && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-0.5 text-[11px] font-bold text-rose-800 ring-1 ring-rose-200">
                        <AlertTriangle className="h-3 w-3" />
                        Speech vs Video Mismatch
                      </span>
                    )}
                    {card.moment.is_camera_blind && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-[11px] font-bold text-amber-900 ring-1 ring-amber-200">
                        <MessageCircleQuestion className="h-3 w-3" />
                        Ask Dadi
                      </span>
                    )}
                    <span className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-bold capitalize ${confPill}`}>
                      <span className="h-1.5 w-1.5 rounded-full bg-current" />
                      {card.vision.confidence} Confidence
                    </span>
                  </div>
                </div>

                {/* Phrase + Ingredient + Hinglish / English / Original Native Toggle */}
                <div className="mt-3">
                  {(() => {
                    const hPhrase =
                      card.vision.hinglish_phrase ||
                      card.moment.hinglish_text ||
                      card.moment.hinglish_phrase ||
                      card.vision.spoken_phrase
                    const ePhrase =
                      card.vision.english_translation ||
                      card.moment.english_text ||
                      hPhrase
                    const oPhrase = card.moment.original_text || card.vision.spoken_phrase
                    const headline =
                      textView === 'english'
                        ? ePhrase
                        : textView === 'original'
                        ? oPhrase
                        : hPhrase
                    const hasDifferentOriginal =
                      oPhrase && headline.trim().toLowerCase() !== oPhrase.trim().toLowerCase()
                    return (
                      <>
                        <h4 className="text-base font-extrabold tracking-tight text-[#231915]">
                          “{headline}”{' '}
                          <span className="font-semibold text-[#6D594D]">· {card.vision.ingredient}</span>
                        </h4>
                        {(ePhrase !== headline ||
                          hasDifferentOriginal ||
                          card.vision.heat_flame_level) && (
                          <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-[#6D594D]">
                            {ePhrase && ePhrase !== headline && (
                              <span className="font-medium text-[#4A3B32]">EN: {ePhrase}</span>
                            )}
                            {hasDifferentOriginal && (
                              <span className="rounded-md bg-[#FAF6F0] px-1.5 py-0.5 text-[11px] text-[#6D594D] ring-1 ring-[#E8DDD0]">
                                Original: {oPhrase}
                              </span>
                            )}
                            {card.vision.heat_flame_level && (
                              <span className="inline-flex items-center gap-1 rounded-full bg-orange-50 px-2 py-0.5 text-[10px] font-bold text-orange-800 ring-1 ring-orange-200/80">
                                <Flame className="h-2.5 w-2.5" />
                                {card.vision.heat_flame_level}
                              </span>
                            )}
                          </div>
                        )}
                      </>
                    )
                  })()}
                </div>

                {card.vision.conflicts_with_speech && card.vision.speech_mismatch_reason && (
                  <p className="mt-2.5 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-medium text-rose-900">
                    {card.vision.speech_mismatch_reason}
                  </p>
                )}

                {/* Segmented Media Overlay Controls + Inline 6s Clip Button */}
                {(annotatedUrl || activeRawUrl || clipUrl) && (
                  <div className="mt-4 space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="inline-flex rounded-xl bg-[#FAF6F0] p-0.5 ring-1 ring-[#E8DDD0]">
                        {(['proof', 'raw', 'mask'] as LayerMode[]).map((m) => (
                          <button
                            key={m}
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation()
                              setLayerMode((prev) => ({ ...prev, [mid]: m }))
                            }}
                            className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                              mode === m
                                ? 'bg-white text-[#231915] shadow-2xs ring-1 ring-[#E8DDD0]'
                                : 'text-[#6D594D] hover:text-[#231915]'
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

                      {clipUrl && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation()
                            setOpenClips((prev) => ({ ...prev, [mid]: !prev[mid] }))
                          }}
                          className="inline-flex items-center gap-1 rounded-xl border border-[#E2D5C5] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#231915] hover:border-[#A83B1E]/40"
                        >
                          <Film className="h-3 w-3 text-[#A83B1E]" />
                          {showClip ? 'Hide 6s Clip' : 'Watch 6s Clip'}
                        </button>
                      )}
                    </div>

                    {mode === 'proof' && annotatedUrl ? (
                      <img
                        src={annotatedUrl}
                        alt={`${mid} CV visual proof`}
                        className="h-52 w-full rounded-xl border border-[#E8DDD0] bg-[#14100E] object-contain"
                      />
                    ) : activeRawUrl ? (
                      <div className="relative overflow-hidden rounded-xl border border-[#E8DDD0] bg-[#14100E]">
                        <img
                          src={activeRawUrl}
                          alt={`${mid} frame ${activeFrameIdx + 1}`}
                          className="h-52 w-full object-contain"
                        />
                        {mode === 'mask' && cv && (
                          <div className="pointer-events-none absolute inset-x-2.5 bottom-2.5 flex flex-wrap gap-1.5 rounded-lg bg-black/75 px-2.5 py-1.5 font-mono text-[10px] text-white backdrop-blur-xs">
                            <span className="text-emerald-300">
                              ROI Area: {cv.segmentation?.ingredient_area_px ?? 0}px ({cv.volumetric?.area_cm2 ?? 0}cm²)
                            </span>
                            {cv.hand_tracking?.detected && (
                              <span className="text-sky-300">
                                · Palm: {cv.hand_tracking.palm_width_px}px
                              </span>
                            )}
                            {cv.detected_objects?.length ? (
                              <span className="text-amber-300">
                                · Utensils: {cv.detected_objects.map((o) => o.label).join(', ')}
                              </span>
                            ) : null}
                          </div>
                        )}
                      </div>
                    ) : null}

                    {showClip && clipUrl && (
                      <video
                        controls
                        autoPlay
                        src={clipUrl}
                        className="h-44 w-full rounded-xl bg-[#14100E] object-cover"
                      />
                    )}

                    {card.moment.keyframe_keys.length > 0 && (
                      <div className="grid grid-cols-4 gap-2">
                        {card.moment.keyframe_keys.slice(0, 4).map((fk, idx) => {
                          const url = resolveMediaUrl(fk, signedUrls)
                          if (!url) return null
                          return (
                            <button
                              key={fk}
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation()
                                setSelectedFrame((prev) => ({ ...prev, [mid]: idx }))
                                if (mode === 'proof') {
                                  setLayerMode((prev) => ({ ...prev, [mid]: 'raw' }))
                                }
                              }}
                              className={`overflow-hidden rounded-lg border-2 transition ${
                                activeFrameIdx === idx
                                  ? 'border-[#A83B1E]'
                                  : 'border-transparent opacity-80 hover:opacity-100'
                              }`}
                            >
                              <img
                                src={url}
                                alt={`${mid} keyframe ${idx + 1}`}
                                className="h-14 w-full object-cover"
                              />
                            </button>
                          )
                        })}
                      </div>
                    )}
                  </div>
                )}

                {/* Highlighted Calibrated Quantity Strip */}
                <div
                  className={`mt-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border px-3.5 py-2.5 text-xs ${
                    isWarnCard
                      ? 'border-amber-200 bg-amber-50/70'
                      : 'border-[#CBEAD9] bg-[#EDF7F2]'
                  }`}
                >
                  <div>
                    {card.calibrated_quantity.max > 0 ? (
                      <>
                        <span className="font-mono text-sm font-bold text-[#1F6E52]">
                          {card.calibrated_quantity.min === card.calibrated_quantity.max
                            ? card.calibrated_quantity.min
                            : `${card.calibrated_quantity.min}–${card.calibrated_quantity.max}`}{' '}
                          {card.calibrated_quantity.unit}
                        </span>
                        {card.vision.quantity.approx_household_equivalent && (
                          <span className="ml-2 text-xs text-[#6D594D]">
                            ≈ {card.vision.quantity.approx_household_equivalent}
                          </span>
                        )}
                      </>
                    ) : (
                      <span className="font-mono text-xs font-bold text-[#1F6E52]">
                        Pan / Simmer Check · Visual Transition
                      </span>
                    )}
                  </div>

                  <span className="rounded-lg bg-white/90 px-2.5 py-1 font-mono text-[10px] font-semibold text-[#6D594D] ring-1 ring-black/5">
                    {cv?.scale_calibration
                      ? `${cv.scale_calibration.reference_label.split('(')[0].trim()} · ${cv.scale_calibration.px_per_cm} px/cm`
                      : `basis: ${card.vision.quantity.basis}`}
                  </span>
                </div>

                {/* Collapsible Technical CV & Audio Telemetry Accordion (Hidden by default so UI stays calm) */}
                <div className="mt-3 border-t border-[#F0E8DE] pt-2.5">
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation()
                      setExpandedTelemetry((prev) => ({ ...prev, [mid]: !prev[mid] }))
                    }}
                    className="flex w-full items-center justify-between text-xs font-semibold text-[#6D594D] hover:text-[#231915]"
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <Cpu className="h-3.5 w-3.5 text-[#A83B1E]" />
                      Show Technical CV &amp; Audio Telemetry
                    </span>
                    {showTech ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                  </button>

                  {showTech && (
                    <div className="mt-3 space-y-2.5 rounded-xl bg-[#FAF6F0] p-3.5 text-[11px] text-[#6D594D] ring-1 ring-[#E8DDD0]">
                      {cv?.volumetric && (
                        <div>
                          <p className="font-bold text-[#231915]">
                            Volumetric &amp; Bulk-Density Estimation
                          </p>
                          <p className="mt-0.5 font-mono text-[#231915]">
                            {cv.volumetric.math_summary}
                          </p>
                          <p className="mt-0.5">
                            Density:{' '}
                            <span className="font-mono font-semibold text-[#231915]">
                              {cv.volumetric.density_source || 'cache_lookup'}
                            </span>
                            {cv.volumetric.density_range_g_cm3?.length === 2
                              ? ` (${cv.volumetric.density_range_g_cm3[0]}–${cv.volumetric.density_range_g_cm3[1]} g/cm³)`
                              : ''}{' '}
                            · CV Uncertainty:{' '}
                            <span className="font-mono font-semibold">
                              {Math.round((cv.volumetric.cv_uncertainty_score || 0) * 100)}%
                            </span>
                          </p>
                        </div>
                      )}

                      <div className="flex flex-wrap gap-1.5">
                        {cv?.detected_objects?.map((obj, idx) => (
                          <span
                            key={idx}
                            className="rounded-md bg-sky-100/80 px-2 py-0.5 font-mono text-[10px] font-semibold text-sky-900"
                          >
                            {obj.label} ({obj.reference_cm}cm)
                          </span>
                        ))}
                        {cv?.temporal_action && (
                          <span className="rounded-md bg-indigo-50 px-2 py-0.5 font-mono text-[10px] font-semibold text-indigo-900">
                            {cv.temporal_action.action_type}
                            {cv.temporal_action.pour_duration_s > 0
                              ? ` · Δt=${cv.temporal_action.pour_duration_s}s`
                              : ''}
                            {cv.temporal_action.container_tilt_deg > 0
                              ? ` · tilt ${cv.temporal_action.container_tilt_deg}°`
                              : ''}
                          </span>
                        )}
                        {cv?.pan_state?.sound_cue_detected && (
                          <span className="rounded-md bg-rose-50 px-2 py-0.5 text-[10px] font-semibold text-rose-900">
                            Audio-Visual: {cv.pan_state.sound_cue_detected}
                          </span>
                        )}
                      </div>

                      <div>
                        <p className="font-bold text-[#231915]">Gesture &amp; Visual Cues</p>
                        <p className="mt-0.5">
                          {card.vision.gesture_analysis.hand_or_utensil} —{' '}
                          {card.vision.gesture_analysis.fill_observation}
                        </p>
                        <p className="mt-0.5 text-[#231915]">
                          Visual cue: {card.vision.visual_cue.description}
                        </p>
                        <ul className="mt-1 list-disc pl-4">
                          {card.vision.evidence.map((ev, i) => (
                            <li key={i}>{ev}</li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  )}
                </div>
              </article>
            )
          })}
        </div>
      </div>
    </div>
  )
}
