import { useEffect, useState } from 'react'
import { ArrowRight, BookOpen, Columns2, Loader2, Sparkles } from 'lucide-react'
import { fetchRecipeLibrary, type AuthSession } from '../api'
import type { RecipeLibraryItem } from '../types'

interface Props {
  session: AuthSession
  onOpenRecipe: (recipeId: string) => void
}

export function RecipeLibraryView({ session, onOpenRecipe }: Props) {
  const [recipes, setRecipes] = useState<RecipeLibraryItem[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [compareIds, setCompareIds] = useState<string[]>([])

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    fetchRecipeLibrary(session)
      .then((res) => {
        if (!cancelled) setRecipes(res.recipes || [])
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Unable to load recipes')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [session])

  function toggleCompare(id: string) {
    setCompareIds((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id)
      if (prev.length >= 2) return [prev[1], id]
      return [...prev, id]
    })
  }

  const comparedRecipes = compareIds
    .map((id) => recipes.find((r) => r.recipe_id === id))
    .filter((r): r is RecipeLibraryItem => Boolean(r))

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#E5C9A8] bg-[#FFFDF8] p-5 shadow-sm">
        <div className="flex items-center gap-2.5">
          <BookOpen className="h-5 w-5 text-[#9E3B1F]" />
          <div>
            <h2 className="text-xl font-extrabold text-[#2D211B]">
              Family Recipe Library &amp; Dish Comparison
            </h2>
            <p className="text-xs text-[#6B5447]">
              Browse saved kitchen recordings or select any 2 recipes to compare calibrated
              ingredients &amp; moments side by side.
            </p>
          </div>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-full bg-[#F4E9DA] px-3 py-1 text-xs font-semibold text-[#5B4538]">
          <Columns2 className="h-3.5 w-3.5 text-[#9E3B1F]" />
          Compare selected: {compareIds.length}/2
        </span>
      </div>

      {loading && (
        <div className="flex items-center gap-2 text-sm text-[#6B5447]">
          <Loader2 className="h-4 w-4 animate-spin text-[#9E3B1F]" />
          Loading recipe library...
        </div>
      )}

      {error && (
        <div className="rounded-xl bg-red-50 p-3 text-xs text-red-800 ring-1 ring-red-200">
          {error}
        </div>
      )}

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        {recipes.map((rec) => {
          const isSelected = compareIds.includes(rec.recipe_id)
          return (
            <article
              key={rec.recipe_id}
              className={`flex flex-col justify-between rounded-2xl border p-5 shadow-sm transition ${
                isSelected
                  ? 'border-[#9E3B1F] bg-amber-50/40 ring-1 ring-[#9E3B1F]'
                  : 'border-[#E5C9A8] bg-[#FFFDF8]'
              }`}
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="rounded-full bg-[#F4E9DA] px-2.5 py-0.5 text-[10px] font-bold uppercase text-[#5B4538]">
                    {rec.is_demo ? 'Sample Video' : rec.cuisine || 'Family Video'}
                  </span>
                  <span className="font-mono text-[10px] text-[#6B5447]">{rec.status}</span>
                </div>
                <h3 className="mt-2 text-lg font-extrabold text-[#2D211B]">{rec.title}</h3>
                {rec.subtitle && (
                  <p className="mt-1 line-clamp-2 text-xs text-[#6B5447]">{rec.subtitle}</p>
                )}
                <div className="mt-3 flex flex-wrap gap-2 text-[11px] font-semibold text-[#5B4538]">
                  <span className="rounded-lg bg-[#FBF6EE] px-2 py-1 ring-1 ring-[#EFE3D2]">
                    {rec.ingredients_count} ingredients
                  </span>
                  <span className="rounded-lg bg-[#FBF6EE] px-2 py-1 ring-1 ring-[#EFE3D2]">
                    {rec.moments_count} CV moments
                  </span>
                </div>
              </div>

              <div className="mt-4 flex items-center justify-between gap-2 border-t border-[#EFE3D2] pt-3">
                <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-[#5B4538]">
                  <input
                    type="checkbox"
                    checked={isSelected}
                    onChange={() => toggleCompare(rec.recipe_id)}
                  />
                  Compare
                </label>
                <button
                  type="button"
                  onClick={() => onOpenRecipe(rec.recipe_id)}
                  className="inline-flex items-center gap-1 rounded-xl bg-[#9E3B1F] px-3 py-1.5 text-xs font-bold text-white hover:bg-[#822F17]"
                >
                  Open
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </article>
          )
        })}
      </div>

      {/* Side-by-Side Dish Comparison Panel */}
      {comparedRecipes.length === 2 && (
        <section className="rounded-2xl border border-[#9E3B1F]/40 bg-[#FFFDF8] p-5 shadow-sm">
          <div className="flex items-center gap-2 border-b border-[#EFE3D2] pb-3">
            <Sparkles className="h-4 w-4 text-[#9E3B1F]" />
            <h3 className="text-base font-extrabold text-[#2D211B]">
              Side-by-Side Dish Comparison
            </h3>
          </div>
          <div className="mt-4 grid gap-4 md:grid-cols-2">
            {comparedRecipes.map((item) => (
              <div
                key={item.recipe_id}
                className="rounded-xl border border-[#E5C9A8] bg-[#FBF6EE] p-4"
              >
                <div className="flex items-center justify-between gap-2">
                  <h4 className="text-base font-extrabold text-[#2D211B]">{item.title}</h4>
                  <span className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-semibold text-[#9E3B1F] ring-1 ring-[#E2CBB2]">
                    {item.cuisine || 'Home Cooking'}
                  </span>
                </div>
                <p className="mt-1 text-xs text-[#6B5447]">
                  {item.moments_count} moments · {item.steps_count} steps · {item.ingredients_count}{' '}
                  calibrated ingredients
                </p>
                <ul className="mt-3 space-y-1.5 text-xs">
                  {item.ingredients.map((ing, i) => (
                    <li
                      key={i}
                      className="flex items-center justify-between rounded-lg bg-white px-2.5 py-1.5 ring-1 ring-[#EFE3D2]"
                    >
                      <span className="font-semibold capitalize text-[#2D211B]">{ing.name}</span>
                      <span className="font-mono font-bold text-[#9E3B1F]">
                        {ing.quantity.min}–{ing.quantity.max} {ing.quantity.unit}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </section>
      )}
    </section>
  )
}
