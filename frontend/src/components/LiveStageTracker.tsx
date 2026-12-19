import { AlertCircle, CheckCircle2, Circle, Loader2, Radio } from 'lucide-react'
import type { PipelineStage } from '../types'

interface Props {
  stages: PipelineStage[]
  overallStatus: string
  error?: string | null
}

const TERMINAL = new Set(['PUBLISHED', 'AWAITING_HUMAN_REVIEW', 'FAILED'])

export function LiveStageTracker({ stages, overallStatus, error }: Props) {
  if (!stages.length) return null

  const doneCount = stages.filter((s) => s.status === 'done').length
  const pct = Math.round((doneCount / Math.max(stages.length, 1)) * 100)
  const isStreaming = !TERMINAL.has(overallStatus)

  return (
    <section className="rounded-2xl border border-[#E5C9A8] bg-[#FFFDF8] p-5 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#EFE3D2] pb-3">
        <div>
          <p className="text-xs font-bold uppercase tracking-wider text-[#9E3B1F]">
            Live AWS Step Functions Pipeline
          </p>
          <h3 className="text-lg font-bold text-[#2D211B]">
            Real-Time Extraction &amp; Multimodal Analysis
          </h3>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {isStreaming && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-800 ring-1 ring-emerald-200">
              <Radio className="h-3 w-3 animate-pulse text-emerald-600" />
              SSE Live Stream
            </span>
          )}
          <span className="rounded-full bg-[#F4E9DA] px-3 py-1 font-mono text-xs font-bold text-[#5B4538]">
            {doneCount}/{stages.length} stages · {overallStatus}
          </span>
        </div>
      </div>

      {/* Live Progress Bar & Waveform */}
      <div className="mt-3 flex items-center gap-3">
        <div className="h-2 flex-1 overflow-hidden rounded-full bg-[#EFE3D2]">
          <div
            className="h-full rounded-full bg-gradient-to-r from-[#9E3B1F] to-amber-500 transition-all duration-300"
            style={{ width: `${Math.max(pct, isStreaming ? 12 : 0)}%` }}
          />
        </div>
        {isStreaming && (
          <div className="flex h-4 items-end gap-0.5" aria-hidden="true">
            {[40, 85, 55, 95, 65, 90, 45].map((h, i) => (
              <span
                key={i}
                className="w-1 animate-pulse rounded-full bg-[#9E3B1F]/70"
                style={{ height: `${h}%`, animationDelay: `${i * 110}ms` }}
              />
            ))}
          </div>
        )}
      </div>

      {error && (
        <div className="mt-3 rounded-xl bg-red-50 p-3 text-xs text-red-800 ring-1 ring-red-200">
          {error}
        </div>
      )}

      <div className="mt-4 grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
        {stages.map((stage) => {
          const isRunning = stage.status === 'running'
          const isDone = stage.status === 'done'
          const isFailed = stage.status === 'failed'

          return (
            <div
              key={stage.id}
              className={`rounded-xl border p-3 transition ${
                isRunning
                  ? 'border-[#9E3B1F] bg-amber-50/70 shadow-xs'
                  : isDone
                  ? 'border-emerald-200 bg-emerald-50/40'
                  : isFailed
                  ? 'border-red-300 bg-red-50'
                  : 'border-[#EFE3D2] bg-[#FBF6EE]/70 opacity-75'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  {isRunning && <Loader2 className="h-4 w-4 animate-spin text-[#9E3B1F]" />}
                  {isDone && <CheckCircle2 className="h-4 w-4 text-emerald-700" />}
                  {isFailed && <AlertCircle className="h-4 w-4 text-red-700" />}
                  {stage.status === 'pending' && <Circle className="h-4 w-4 text-[#C6B099]" />}
                  <span className="text-xs font-bold text-[#2D211B]">{stage.label}</span>
                </div>
                <span className="rounded bg-white/80 px-1.5 py-0.5 text-[10px] font-semibold text-[#6B5447] ring-1 ring-[#E8D7C3]">
                  {stage.service}
                </span>
              </div>
              <p className="mt-1.5 text-[11px] leading-snug text-[#5B4538]">{stage.detail}</p>
            </div>
          )
        })}
      </div>
    </section>
  )
}
