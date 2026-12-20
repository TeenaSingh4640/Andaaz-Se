import { AlertCircle, CheckCircle2, Loader2 } from 'lucide-react'
import type { PipelineStage } from '../types'

interface Props {
  stages: PipelineStage[]
  overallStatus: string
  dishName?: string
  cuisine?: string
  momentsCount?: number
  error?: string | null
  onJumpToInsights?: () => void
}

const TERMINAL = new Set(['PUBLISHED', 'AWAITING_HUMAN_REVIEW', 'FAILED'])

export function LiveStageTracker({
  stages,
  overallStatus,
  dishName,
  cuisine,
  momentsCount,
  error,
  onJumpToInsights,
}: Props) {
  if (!stages.length) return null

  const doneCount = stages.filter((s) => s.status === 'done').length
  const runningStage = stages.find((s) => s.status === 'running')
  const pct = Math.round((doneCount / Math.max(stages.length, 1)) * 100)
  const isStreaming = !TERMINAL.has(overallStatus)

  return (
    <section className="mx-auto max-w-4xl rounded-2xl border border-[#E8DDD0] bg-white p-6 shadow-[0_6px_24px_rgb(35,25,21,0.03)]">
      {/* Top Row: Dish Identity & SSE Live Pill */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-xl font-extrabold tracking-tight text-[#231915] sm:text-2xl">
              {dishName || 'Analyzing Cooking Video...'}
            </h2>
            {cuisine && (
              <span className="rounded-full border border-[#E8DDD0] bg-[#FAF6F0] px-2.5 py-0.5 text-[11px] font-semibold text-[#6D594D]">
                {cuisine}
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-[#6D594D]">
            {runningStage?.detail || 'Synchronizing speech, utensils, and calibrated measurements across the timeline.'}
          </p>
        </div>

        <span
          className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[11px] font-bold ${
            overallStatus === 'FAILED'
              ? 'bg-rose-50 text-rose-800 ring-1 ring-rose-200'
              : 'bg-[#EDF7F2] text-[#1F6E52]'
          }`}
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              isStreaming
                ? 'animate-pulse bg-[#1F6E52]'
                : overallStatus === 'FAILED'
                ? 'bg-rose-600'
                : 'bg-[#1F6E52]'
            }`}
          />
          {isStreaming ? 'SSE Live Stream' : overallStatus}
        </span>
      </div>

      {/* Clean Progress Bar */}
      <div className="mt-5">
        <div className="flex items-center justify-between text-xs">
          <span className="font-semibold text-[#231915]">
            Stage {Math.min(doneCount + (runningStage ? 1 : 0), stages.length)} of {stages.length}
            {runningStage ? ` · ${runningStage.label}` : ' · Completed'}
          </span>
          <span className="font-mono font-bold text-[#6D594D]">{pct}%</span>
        </div>
        <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#EFE6DA]">
          <div
            className="h-full rounded-full bg-gradient-to-r from-[#A83B1E] via-[#C66B2B] to-[#1F6E52] transition-all duration-300"
            style={{ width: `${Math.max(pct, isStreaming ? 10 : 0)}%` }}
          />
        </div>
      </div>

      {/* Calm Horizontal Stage Pill Stepper */}
      <div className="mt-4 flex flex-wrap gap-2">
        {stages.map((stage, idx) => {
          const isRunning = stage.status === 'running'
          const isDone = stage.status === 'done'
          const isFailed = stage.status === 'failed'
          const label = /^\d+\./.test(stage.label) ? stage.label : `${idx + 1}. ${stage.label}`

          return (
            <span
              key={stage.id}
              title={`${stage.service}: ${stage.detail}`}
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[11px] font-semibold transition ${
                isRunning
                  ? 'border-[#E7B5A5] bg-[#FDF3EF] text-[#A83B1E]'
                  : isDone
                  ? 'border-[#CBEAD9] bg-[#EDF7F2] text-[#1F6E52]'
                  : isFailed
                  ? 'border-rose-300 bg-rose-50 text-rose-800'
                  : 'border-transparent bg-[#F4EFE8] text-[#7D6A5E]'
              }`}
            >
              {isRunning && <Loader2 className="h-3 w-3 animate-spin" />}
              {isDone && <CheckCircle2 className="h-3 w-3" />}
              {isFailed && <AlertCircle className="h-3 w-3" />}
              {label}
            </span>
          )
        })}
      </div>

      {error && (
        <div className="mt-4 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800">
          {error}
        </div>
      )}

      {/* Clean Footer Strip */}
      <div className="mt-5 flex flex-wrap items-center justify-between gap-2 border-t border-[#F0E8DE] pt-3.5 text-xs text-[#6D594D]">
        <span>
          {typeof momentsCount === 'number' && momentsCount > 0
            ? `Detected ${momentsCount} culinary moments across video timeline`
            : isStreaming
            ? 'Streaming CV telemetry & moments live...'
            : 'Pipeline execution complete'}
        </span>
        {onJumpToInsights && typeof momentsCount === 'number' && momentsCount > 0 && (
          <button
            type="button"
            onClick={onJumpToInsights}
            className="rounded-xl border border-[#E2D5C5] bg-white px-3 py-1.5 text-xs font-semibold text-[#231915] hover:border-[#A83B1E]/40 hover:text-[#A83B1E]"
          >
            View Video Insights ↓
          </button>
        )}
      </div>
    </section>
  )
}
