import { useState } from 'react'
import {
  Camera,
  Clock,
  Film,
  MessageCircleQuestion,
} from 'lucide-react'
import { resolveMediaUrl, type AuthSession } from '../api'
import type { PublishedRecipe, RecipeStep } from '../types'
import { PollyPlayer } from './PollyPlayer'

interface Props {
  session: AuthSession
  recipe: PublishedRecipe
  signedUrls?: Record<string, string>
  onOpenPanCheck: (step: RecipeStep) => void
}

const TRUST_BADGE_STYLE: Record<string, string> = {
  'Verified by Family': 'bg-purple-100 text-purple-900',
  'Anchored to Scale': 'bg-emerald-100 text-emerald-900',
  'Estimated from Video': 'bg-amber-100 text-amber-900',
}

const CONFIDENCE_BADGE: Record<string, string> = {
  high: 'bg-emerald-50 text-emerald-800 ring-1 ring-emerald-200',
  medium: 'bg-amber-50 text-amber-800 ring-1 ring-amber-200',
  low: 'bg-rose-50 text-rose-800 ring-1 ring-rose-200',
}

function formatMs(ms: number): string {
  const s = Math.floor(ms / 1000)
  const mins = Math.floor(s / 60)
  const rem = s % 60
  return `${mins}:${rem.toString().padStart(2, '0')}`
}

export function PublishedRecipeView({ session, recipe, signedUrls, onOpenPanCheck }: Props) {
  const [activeClipStepId, setActiveClipStepId] = useState<string | null>(null)

  return (
    <section className="space-y-6">
      <div className="rounded-2xl border border-emerald-300 bg-[#FFFDF8] p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <span className="rounded-full bg-emerald-100 px-3 py-1 text-xs font-bold text-emerald-900">
              Published Grounded Recipe
            </span>
            <h3 className="mt-2 text-2xl font-extrabold text-[#2D211B]">{recipe.title}</h3>
            {recipe.subtitle && (
              <p className="mt-0.5 text-xs text-[#6B5447]">{recipe.subtitle}</p>
            )}
          </div>
          <div className="flex gap-4 text-center">
            <div>
              <p className="text-xl font-extrabold text-[#9E3B1F]">{recipe.moments_count}</p>
              <p className="text-[11px] text-[#6B5447]">Moments</p>
            </div>
            <div>
              <p className="text-xl font-extrabold text-purple-800">
                {recipe.human_confirmed_count}
              </p>
              <p className="text-[11px] text-[#6B5447]">Family Confirmed</p>
            </div>
          </div>
        </div>
      </div>

      <PollyPlayer session={session} recipeId={recipe.recipe_id} isDemo={recipe.is_demo} />

      <div className="grid gap-8 lg:grid-cols-3">
        <aside className="rounded-2xl border border-[#E5C9A8] bg-[#FFFDF8] p-5 shadow-sm lg:col-span-1">
          <h4 className="text-lg font-bold text-[#2D211B]">Calibrated Ingredients</h4>
          <p className="mt-1 text-xs text-[#6B5447]">
            Numeric ranges with trust badge &amp; transcript proof.
          </p>
          <ul className="mt-4 space-y-3">
            {recipe.ingredients.map((ing, idx) => (
              <li key={idx} className="rounded-xl border border-[#EFE3D2] bg-[#FBF6EE] p-3">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="font-semibold capitalize text-[#2D211B]">{ing.name}</span>
                  <span className="font-mono text-sm font-bold text-[#9E3B1F]">
                    {ing.quantity.min === ing.quantity.max
                      ? `${ing.quantity.min}`
                      : `${ing.quantity.min}–${ing.quantity.max}`}{' '}
                    {ing.quantity.unit}
                  </span>
                </div>
                {ing.quantity.approx_household_equivalent && (
                  <p className="mt-0.5 text-xs text-[#5B4538]">
                    ≈ {ing.quantity.approx_household_equivalent}
                  </p>
                )}
                <div className="mt-2 flex flex-wrap gap-1.5 text-[11px] font-semibold">
                  <span
                    className={`rounded-full px-2 py-0.5 ${
                      TRUST_BADGE_STYLE[ing.quantity.trust_badge || 'Estimated from Video'] ||
                      'bg-stone-100'
                    }`}
                  >
                    {ing.quantity.trust_badge || ing.quantity.source}
                  </span>
                  <span
                    className={`rounded-full px-2 py-0.5 ${
                      CONFIDENCE_BADGE[ing.quantity.confidence] || ''
                    }`}
                  >
                    {ing.quantity.confidence}
                  </span>
                </div>
                <p className="mt-1.5 text-[11px] italic text-[#6B5447]">
                  “{ing.transcript_snippet}” ({formatMs(ing.start_ms)})
                </p>
              </li>
            ))}
          </ul>
        </aside>

        <div className="space-y-4 lg:col-span-2">
          <h4 className="text-lg font-bold text-[#2D211B]">
            Steps · “Look for this” &amp; “Watch Dadi do it”
          </h4>
          {recipe.steps.map((step) => {
            const bestKey =
              step.keyframe_keys[step.best_frame_index ?? 0] || step.keyframe_keys[0]
            const frameUrl = resolveMediaUrl(bestKey, signedUrls)
            const clipUrl = resolveMediaUrl(step.clip_key, signedUrls)
            const showClip = activeClipStepId === step.step_id

            return (
              <article
                key={step.step_id}
                className="rounded-2xl border border-[#E5C9A8] bg-[#FFFDF8] p-5 shadow-sm"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <span className="flex h-7 w-7 items-center justify-center rounded-full bg-[#9E3B1F] text-xs font-bold text-white">
                      {step.step_number}
                    </span>
                    <h5 className="text-base font-bold text-[#2D211B]">{step.title}</h5>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {step.trust_badge && (
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                          TRUST_BADGE_STYLE[step.trust_badge] || 'bg-stone-100'
                        }`}
                      >
                        {step.trust_badge}
                      </span>
                    )}
                    <span className="inline-flex items-center gap-1 rounded-full bg-[#F4E9DA] px-2.5 py-1 font-mono text-xs text-[#5B4538]">
                      <Clock className="h-3.5 w-3.5" />
                      {formatMs(step.start_ms)}–{formatMs(step.end_ms)}
                    </span>
                  </div>
                </div>

                <p className="mt-3 text-sm leading-relaxed text-[#3E2F27]">{step.instruction}</p>

                <div className="mt-3 rounded-xl bg-[#FBF6EE] p-3 text-xs text-[#5B4538] ring-1 ring-[#EFE3D2]">
                  <span className="font-semibold text-[#9E3B1F]">
                    Dadi&apos;s Original Hindi Cue:{' '}
                  </span>
                  “{step.transcript_snippet}”
                </div>

                <div className="mt-3 grid gap-3 rounded-xl border border-[#EFE3D2] bg-white p-3 sm:grid-cols-3">
                  {frameUrl && (
                    <img
                      src={frameUrl}
                      alt={`Look for this: ${step.title}`}
                      className="h-24 w-full rounded-lg object-cover sm:col-span-1"
                    />
                  )}
                  <div className="sm:col-span-2">
                    <p className="text-xs font-bold uppercase text-[#9E3B1F]">Look for this</p>
                    <p className="mt-1 text-xs text-[#3E2F27]">{step.visual_cue_description}</p>
                  </div>
                </div>

                {showClip && clipUrl && (
                  <video
                    controls
                    autoPlay
                    src={clipUrl}
                    className="mt-3 h-44 w-full rounded-xl bg-black object-cover"
                  />
                )}

                {step.ask_dadi_cue && (
                  <div className="mt-3 rounded-xl bg-amber-50 p-3 text-xs text-amber-950 ring-1 ring-amber-200">
                    <div className="flex items-center gap-1.5 font-bold">
                      <MessageCircleQuestion className="h-4 w-4 text-amber-700" />
                      {step.ask_dadi_cue}
                    </div>
                    {step.family_note && (
                      <p className="mt-1 text-[#4A382E]">
                        <span className="font-semibold">Family Note: </span>
                        {step.family_note}
                      </p>
                    )}
                  </div>
                )}

                <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[#F0E4D4] pt-3">
                  <div>
                    {clipUrl && (
                      <button
                        type="button"
                        onClick={() => setActiveClipStepId(showClip ? null : step.step_id)}
                        className="inline-flex items-center gap-1.5 rounded-xl bg-[#F4E9DA] px-3.5 py-1.5 text-xs font-semibold text-[#3E2F27] hover:bg-[#EAD9C3]"
                      >
                        <Film className="h-3.5 w-3.5 text-[#9E3B1F]" />
                        {showClip ? 'Hide Clip' : 'Watch Dadi do it (6s)'}
                      </button>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => onOpenPanCheck(step)}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-[#D8BE9F] bg-white px-3.5 py-1.5 text-xs font-semibold text-[#9E3B1F] hover:bg-[#FBF6EE]"
                  >
                    <Camera className="h-3.5 w-3.5" />
                    Pan-Check My Kadhai
                  </button>
                </div>
              </article>
            )
          })}
        </div>
      </div>
    </section>
  )
}
