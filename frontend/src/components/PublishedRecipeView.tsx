import { useState } from 'react'
import {
  ArrowLeft,
  Camera,
  Check,
  Eye,
  MessageCircle,
  Play,
  Trash2,
} from 'lucide-react'
import { resolveMediaUrl, type AuthSession } from '../api'
import type { PublishedRecipe, RecipeClassification, RecipeStep } from '../types'
import { PollyPlayer } from './PollyPlayer'

interface Props {
  session: AuthSession
  recipe: PublishedRecipe
  signedUrls?: Record<string, string>
  classification?: RecipeClassification | null
  onBack?: () => void
  backLabel?: string
  onDelete?: () => void
  onOpenPanCheck: (step: RecipeStep, targetFrameUrl?: string | null) => void
}

function formatMs(ms: number): string {
  const s = Math.floor(ms / 1000)
  const mins = Math.floor(s / 60)
  const rem = s % 60
  return `${mins}:${rem.toString().padStart(2, '0')}`
}

export function PublishedRecipeView({
  session,
  recipe,
  signedUrls,
  classification,
  onBack,
  backLabel = 'Published videos',
  onDelete,
  onOpenPanCheck,
}: Props) {
  const [activeClipStepId, setActiveClipStepId] = useState<string | null>(null)
  const [heroClipStep, setHeroClipStep] = useState<RecipeStep | null>(
    recipe.steps[0] || null
  )

  const heroClipUrl = resolveMediaUrl(heroClipStep?.clip_key, signedUrls)
  const heroFrameKey =
    heroClipStep?.keyframe_keys[heroClipStep.best_frame_index ?? 0] ||
    heroClipStep?.keyframe_keys[0]
  const heroFrameUrl = resolveMediaUrl(heroFrameKey, signedUrls)

  const dishLabel = classification?.dish_type === 'sweet' ? 'Sweet' : 'Savory'
  const timeBucket = classification?.cooking_time_bucket || 'Medium (15-30 min)'
  const shortTime = timeBucket.split(' ')[0]

  return (
    <section className="space-y-8">
      {/* Top Back Link + Delete */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        {onBack ? (
          <button
            type="button"
            onClick={onBack}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#C86E12] hover:text-[#251811]"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            {backLabel}
          </button>
        ) : (
          <span />
        )}
        {onDelete && (
          <button
            type="button"
            onClick={onDelete}
            className="inline-flex items-center gap-1.5 rounded-full border border-rose-200 bg-rose-50 px-3.5 py-1.5 text-xs font-semibold text-rose-800 hover:bg-rose-100"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Delete recipe
          </button>
        )}
      </div>

      {/* Main 2-column Editorial Layout */}
      <div className="grid gap-8 lg:grid-cols-12">
        {/* Left Column: Header + Ingredients */}
        <div className="space-y-8 lg:col-span-7">
          <div>
            <div className="flex flex-wrap gap-1.5 text-[11px] font-bold">
              <span className="rounded-full bg-[#FAF0DC] px-2.5 py-0.5 text-[#9A5B13]">
                {dishLabel}
              </span>
              <span className="rounded-full bg-[#F4ECDF] px-2.5 py-0.5 text-[#5C483A]">
                {shortTime}
                {classification?.estimated_cook_minutes
                  ? ` · ${classification.estimated_cook_minutes} min`
                  : ''}
              </span>
              {classification?.custom_folder && (
                <span className="rounded-full bg-[#F4ECDF] px-2.5 py-0.5 text-[#5C483A]">
                  {classification.custom_folder}
                </span>
              )}
            </div>

            <h2 className="font-display mt-3 text-4xl font-bold leading-tight text-[#251811] sm:text-5xl">
              {recipe.title}
            </h2>
            {recipe.subtitle && (
              <p className="mt-2.5 max-w-xl text-sm leading-relaxed text-[#6F5A4B]">
                {recipe.subtitle}
              </p>
            )}
          </div>

          {/* Ingredients Grid */}
          <div className="space-y-3">
            <div className="flex items-baseline justify-between">
              <h3 className="font-display text-2xl font-bold text-[#251811]">
                Ingredients
              </h3>
              <span className="text-xs text-[#8B7361]">
                Ranges, calibrated from the video
              </span>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              {recipe.ingredients.map((ing, idx) => {
                const isFamilyConfirmed =
                  ing.quantity.source === 'human_confirmed' ||
                  ing.quantity.trust_badge === 'Verified by Family'
                const qtyText =
                  ing.quantity.min === ing.quantity.max
                    ? `${ing.quantity.min} ${ing.quantity.unit}`
                    : `${ing.quantity.min}–${ing.quantity.max} ${ing.quantity.unit}`

                return (
                  <div
                    key={idx}
                    className="rounded-2xl border border-[#E8DBC8] bg-white p-4 shadow-2xs"
                  >
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="text-xs font-semibold capitalize text-[#6F5A4B]">
                        {ing.name}
                      </span>
                      <span className="font-mono text-[11px] text-[#8B7361]">
                        {formatMs(ing.start_ms)}
                      </span>
                    </div>

                    <p className="font-display mt-1 text-2xl font-bold text-[#251811]">
                      {qtyText}
                    </p>

                    {/* Range Indicator Bar */}
                    <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-[#F3E7D7]">
                      <div className="ml-[18%] h-full w-[48%] rounded-full bg-[#DF861D]" />
                    </div>

                    <div className="mt-2.5 flex items-center justify-between gap-2">
                      <span className="text-[11px] text-[#8B7361]">
                        {ing.quantity.approx_household_equivalent
                          ? `≈ ${ing.quantity.approx_household_equivalent}`
                          : ing.quantity.basis || 'Measured from video'}
                      </span>
                      {isFamilyConfirmed && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-[#251811] px-2.5 py-0.5 text-[10px] font-bold text-white">
                          <Check className="h-2.5 w-2.5" />
                          Confirmed
                        </span>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        </div>

        {/* Right Sidebar: Video Card + Narration + Pan-Check CTA */}
        <aside className="space-y-4 lg:col-span-5">
          {/* Dark Video Preview Card */}
          <div className="overflow-hidden rounded-3xl bg-[#251811] text-white shadow-sm">
            <div className="relative flex h-56 items-center justify-center bg-[#2B1B12]">
              {heroClipUrl ? (
                <video
                  key={heroClipUrl}
                  controls
                  poster={heroFrameUrl || undefined}
                  src={heroClipUrl}
                  className="h-full w-full object-cover"
                />
              ) : heroFrameUrl ? (
                <img
                  src={heroFrameUrl}
                  alt={recipe.title}
                  className="h-full w-full object-cover"
                />
              ) : (
                <div className="flex h-24 w-24 items-center justify-center rounded-full bg-[#9E3B1F] ring-8 ring-[#3A2418]">
                  <Play className="ml-1 h-8 w-8 fill-current text-white" />
                </div>
              )}
            </div>
            <div className="flex items-center justify-between px-4 py-3 text-[11px] text-[#C7B29F]">
              <span>
                {heroClipStep
                  ? `Step ${heroClipStep.step_number} · ${formatMs(heroClipStep.start_ms)}`
                  : recipe.title}
              </span>
              <span>{recipe.steps.length} steps</span>
            </div>
          </div>

          <PollyPlayer
            session={session}
            recipeId={recipe.recipe_id}
            isDemo={recipe.is_demo}
          />

          {/* Pan-Check CTA Card */}
          {recipe.steps.length > 0 && (
            <div className="rounded-3xl border border-[#EFE0C9] bg-[#F6E9D2] p-5">
              <div className="flex items-center gap-3.5">
                <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full bg-[#9E3B1F] text-white ring-4 ring-[#EAD3B1]">
                  <Camera className="h-4 w-4" />
                </div>
                <div>
                  <h4 className="text-sm font-bold text-[#251811]">
                    Not sure it&apos;s ready?
                  </h4>
                  <p className="mt-0.5 text-xs text-[#6F5A4B]">
                    Photograph your pan and compare it with Dadi&apos;s.
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  const s = heroClipStep || recipe.steps[0]
                  const fk =
                    s.keyframe_keys[s.best_frame_index ?? 0] || s.keyframe_keys[0]
                  onOpenPanCheck(s, resolveMediaUrl(fk, signedUrls))
                }}
                className="mt-4 w-full rounded-full bg-[#251811] py-2.5 text-xs font-bold text-white transition hover:bg-[#3A271C]"
              >
                Open Pan-Check
              </button>
            </div>
          )}
        </aside>
      </div>

      {/* Steps Section */}
      <div className="space-y-4">
        <div className="flex items-baseline justify-between">
          <h3 className="font-display text-2xl font-bold text-[#251811]">Steps</h3>
          <span className="text-xs text-[#8B7361]">
            {recipe.steps.length} steps · tap a clip to watch it
          </span>
        </div>

        <div className="space-y-4">
          {recipe.steps.map((step) => {
            const bestKey =
              step.keyframe_keys[step.best_frame_index ?? 0] || step.keyframe_keys[0]
            const frameUrl = resolveMediaUrl(bestKey, signedUrls)
            const clipUrl = resolveMediaUrl(step.clip_key, signedUrls)
            const showClip = activeClipStepId === step.step_id

            return (
              <article
                key={step.step_id}
                className="rounded-3xl border border-[#E8DBC8] bg-white p-6 shadow-2xs"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#251811] font-display text-sm font-bold text-white">
                      {step.step_number}
                    </span>
                    <h4 className="font-display text-xl font-bold text-[#251811]">
                      {step.title}
                    </h4>
                  </div>
                  <span className="rounded-full bg-[#F4ECDF] px-2.5 py-1 font-mono text-[11px] font-semibold text-[#6F5A4B]">
                    {formatMs(step.start_ms)}
                  </span>
                </div>

                <p className="mt-3 pl-11 text-sm leading-relaxed text-[#4A382E]">
                  {step.instruction}
                </p>

                <div className="mt-4 space-y-3 pl-11">
                  {step.visual_cue_description && (
                    <div className="flex items-start gap-2 rounded-2xl bg-[#FBF0DE] px-4 py-3 text-xs text-[#7D4910]">
                      <Eye className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#C86E12]" />
                      <span>
                        <strong className="font-bold">Look for:</strong>{' '}
                        {step.visual_cue_description}
                      </span>
                    </div>
                  )}

                  {step.ask_dadi_cue && (
                    <div className="flex items-start gap-2 rounded-2xl bg-[#251811] px-4 py-3 text-xs text-[#F5E6CD]">
                      <MessageCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#DF861D]" />
                      <span>
                        {step.ask_dadi_cue}
                        {step.family_note ? ` — ${step.family_note}` : ''}
                      </span>
                    </div>
                  )}

                  {showClip && clipUrl && (
                    <video
                      controls
                      autoPlay
                      src={clipUrl}
                      className="h-52 w-full rounded-2xl bg-black object-cover"
                    />
                  )}

                  {/* Keyframes Strip + Clip + Pan-Check */}
                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    {step.keyframe_keys.slice(0, 4).map((k, kIdx) => {
                      const url = resolveMediaUrl(k, signedUrls)
                      return url ? (
                        <img
                          key={k}
                          src={url}
                          alt={`Step ${step.step_number} frame ${kIdx + 1}`}
                          className="h-11 w-14 rounded-xl object-cover ring-1 ring-[#E8DBC8]"
                        />
                      ) : null
                    })}

                    {clipUrl && (
                      <button
                        type="button"
                        onClick={() => {
                          setHeroClipStep(step)
                          setActiveClipStepId(showClip ? null : step.step_id)
                        }}
                        className="inline-flex items-center gap-1.5 rounded-full border border-[#DECBB4] bg-white px-3.5 py-2 text-xs font-bold text-[#251811] hover:bg-[#FAF5ED]"
                      >
                        <Play className="h-3 w-3 fill-current" />
                        {showClip ? 'Hide clip' : '6s clip'}
                      </button>
                    )}

                    <button
                      type="button"
                      onClick={() => onOpenPanCheck(step, frameUrl)}
                      className="inline-flex items-center gap-1.5 rounded-full bg-[#DF861D] px-4 py-2 text-xs font-bold text-white hover:bg-[#C97514]"
                    >
                      <Camera className="h-3.5 w-3.5" />
                      Is it ready? Pan-Check
                    </button>
                  </div>
                </div>
              </article>
            )
          })}
        </div>
      </div>
    </section>
  )
}
