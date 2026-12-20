import { useEffect, useState } from 'react'
import { Loader2, Plus, UtensilsCrossed } from 'lucide-react'
import { fetchRecipeLibrary, type AuthSession } from '../api'
import type { RecipeLibraryItem } from '../types'

interface Props {
  session: AuthSession
  onAnalyzeNew?: () => void
  onOpenRecipe: (recipeId: string) => void
}

export function RecipeLibraryView({ session, onAnalyzeNew, onOpenRecipe }: Props) {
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
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-extrabold tracking-tight text-[#231915]">Recipe Library</h2>
          <p className="mt-1 text-xs text-[#6D594D]">
            Calibrated family recipes analyzed from cooking videos. Select any two to compare side
            by side.
          </p>
        </div>

        {onAnalyzeNew && (
          <button
            type="button"
            onClick={onAnalyzeNew}
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#A83B1E] px-4 py-2 text-xs font-bold text-white shadow-xs hover:bg-[#8E3016]"
          >
            <Plus className="h-3.5 w-3.5" />
            Analyze New Video
          </button>
        )}
      </div>

      {loading && (
        <div className="flex items-center gap-2 text-sm text-[#6D594D]">
          <Loader2 className="h-4 w-4 animate-spin text-[#A83B1E]" />
          Loading recipe library...
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          {error}
        </div>
      )}

      <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-3">
        {recipes.map((rec) => {
          const isSelected = compareIds.includes(rec.recipe_id)
          return (
            <article
              key={rec.recipe_id}
              className={`flex flex-col justify-between overflow-hidden rounded-2xl border bg-white shadow-[0_4px_18px_rgb(35,25,21,0.03)] transition ${
                isSelected ? 'border-[#A83B1E] ring-1 ring-[#A83B1E]/30' : 'border-[#E8DDD0]'
              }`}
            >
              <div>
                <div className="flex items-center justify-between bg-[#FAF6F0] px-4 py-3 border-b border-[#EFE6DA]">
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-white px-2.5 py-0.5 text-[10px] font-bold text-[#6D594D] ring-1 ring-[#E8DDD0]">
                    <UtensilsCrossed className="h-2.5 w-2.5 text-[#A83B1E]" />
                    {rec.is_demo ? 'Sample Recipe' : rec.cuisine || 'Home Cooking'}
                  </span>
                  <span className="font-mono text-[11px] font-semibold text-[#6D594D]">
                    {rec.moments_count} moments
                  </span>
                </div>

                <div className="p-4">
                  <h3 className="text-base font-extrabold text-[#231915]">{rec.title}</h3>
                  {rec.subtitle && (
                    <p className="mt-1 line-clamp-2 text-xs leading-relaxed text-[#6D594D]">
                      {rec.subtitle}
                    </p>
                  )}
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 border-t border-[#F2EAE0] px-4 py-3">
                <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-semibold text-[#6D594D]">
                  <input
                    type="checkbox"
                    checked={isSelected}
                    onChange={() => toggleCompare(rec.recipe_id)}
                    className="h-3.5 w-3.5 rounded accent-[#A83B1E]"
                  />
                  Compare
                </label>

                <button
                  type="button"
                  onClick={() => onOpenRecipe(rec.recipe_id)}
                  className="rounded-xl bg-[#A83B1E] px-4 py-1.5 text-xs font-bold text-white hover:bg-[#8E3016]"
                >
                  Open
                </button>
              </div>
            </article>
          )
        })}
      </div>

      {/* Crisp Side-by-Side Comparison Table matching Stitch Screen 6 */}
      {comparedRecipes.length === 2 && (
        <section className="rounded-2xl border border-[#E8DDD0] bg-white p-5 shadow-[0_4px_20px_rgb(35,25,21,0.03)]">
          <div className="flex items-center justify-between pb-3">
            <h3 className="text-base font-extrabold text-[#231915]">Side-by-Side Comparison</h3>
            <span className="font-mono text-xs text-[#6D594D]">2 recipes selected</span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#EFE6DA] text-[#6D594D]">
                  <th className="py-2.5 pr-4 font-semibold">Metric / Ingredient</th>
                  <th className="py-2.5 px-4 text-sm font-extrabold text-[#231915]">
                    {comparedRecipes[0].title}
                  </th>
                  <th className="py-2.5 pl-4 text-sm font-extrabold text-[#231915]">
                    {comparedRecipes[1].title}
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F2EAE0]">
                <tr>
                  <td className="py-3 pr-4 font-medium text-[#6D594D]">Cuisine</td>
                  <td className="py-3 px-4 font-semibold text-[#231915]">
                    {comparedRecipes[0].cuisine || 'Home Cooking'}
                  </td>
                  <td className="py-3 pl-4 font-semibold text-[#231915]">
                    {comparedRecipes[1].cuisine || 'Home Cooking'}
                  </td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-medium text-[#6D594D]">Detected Moments</td>
                  <td className="py-3 px-4 font-mono font-semibold">
                    {comparedRecipes[0].moments_count} moments
                  </td>
                  <td className="py-3 pl-4 font-mono font-semibold">
                    {comparedRecipes[1].moments_count} moments
                  </td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-medium text-[#6D594D]">Ingredients Count</td>
                  <td className="py-3 px-4 font-mono font-semibold">
                    {comparedRecipes[0].ingredients_count} items
                  </td>
                  <td className="py-3 pl-4 font-mono font-semibold">
                    {comparedRecipes[1].ingredients_count} items
                  </td>
                </tr>
                {Array.from({
                  length: Math.max(
                    comparedRecipes[0].ingredients.length,
                    comparedRecipes[1].ingredients.length
                  ),
                })
                  .slice(0, 6)
                  .map((_, idx) => {
                    const leftIng = comparedRecipes[0].ingredients[idx]
                    const rightIng = comparedRecipes[1].ingredients[idx]
                    return (
                      <tr key={idx}>
                        <td className="py-2.5 pr-4 font-medium text-[#6D594D]">
                          Ingredient #{idx + 1}
                        </td>
                        <td className="py-2.5 px-4">
                          {leftIng ? (
                            <span>
                              <strong className="capitalize text-[#231915]">{leftIng.name}</strong>{' '}
                              <span className="font-mono text-[#1F6E52]">
                                ({leftIng.quantity.min}–{leftIng.quantity.max}{' '}
                                {leftIng.quantity.unit})
                              </span>
                            </span>
                          ) : (
                            <span className="text-[#B8A99D]">—</span>
                          )}
                        </td>
                        <td className="py-2.5 pl-4">
                          {rightIng ? (
                            <span>
                              <strong className="capitalize text-[#231915]">{rightIng.name}</strong>{' '}
                              <span className="font-mono text-[#1F6E52]">
                                ({rightIng.quantity.min}–{rightIng.quantity.max}{' '}
                                {rightIng.quantity.unit})
                              </span>
                            </span>
                          ) : (
                            <span className="text-[#B8A99D]">—</span>
                          )}
                        </td>
                      </tr>
                    )
                  })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </section>
  )
}
