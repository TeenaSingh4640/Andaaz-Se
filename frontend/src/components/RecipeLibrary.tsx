import { useState } from 'react'
import { Clock, Folder, FolderPlus, Sparkles, Utensils } from 'lucide-react'
import { createCustomFolder, organizeRecipe, type AuthSession } from '../api'
import type { CookingTimeBucket, DishType, RecipeLibraryItem } from '../types'

interface Props {
  session: AuthSession
  recipes: RecipeLibraryItem[]
  customFolders: string[]
  onRefresh: () => void
  onSelectRecipe: (recipeId: string) => void
}

type GroupMode = 'all' | 'dish_type' | 'cooking_time' | 'custom_folders'

const TIME_BUCKETS: CookingTimeBucket[] = [
  'Quick (Under 15 min)',
  'Medium (15-30 min)',
  'Slow Cook (30+ min)',
]

export function RecipeLibrary({
  session,
  recipes,
  customFolders,
  onRefresh,
  onSelectRecipe,
}: Props) {
  const [groupMode, setGroupMode] = useState<GroupMode>('all')
  const [selectedFilter, setSelectedFilter] = useState<string>('ALL')
  const [newFolderName, setNewFolderName] = useState('')
  const [busyId, setBusyId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function handleCreateFolder() {
    const trimmed = newFolderName.trim()
    if (!trimmed) return
    setError(null)
    try {
      await createCustomFolder(session, trimmed)
      setNewFolderName('')
      setGroupMode('custom_folders')
      setSelectedFilter(trimmed)
      onRefresh()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to create folder')
    }
  }

  async function handleOrganize(
    recipeId: string,
    updates: {
      dish_type?: DishType
      cooking_time_bucket?: CookingTimeBucket
      custom_folder?: string
    }
  ) {
    setBusyId(recipeId)
    setError(null)
    try {
      await organizeRecipe(session, recipeId, updates)
      onRefresh()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to update recipe folder')
    } finally {
      setBusyId(null)
    }
  }

  const folderOptions = Array.from(
    new Set([
      ...customFolders,
      ...recipes.map((r) => r.classification?.custom_folder).filter((x): x is string => Boolean(x)),
    ])
  )

  const filteredRecipes = recipes.filter((r) => {
    if (selectedFilter === 'ALL') return true
    const cls = r.classification
    if (groupMode === 'dish_type') {
      return (cls?.dish_type || 'savory') === selectedFilter
    }
    if (groupMode === 'cooking_time') {
      return (cls?.cooking_time_bucket || 'Medium (15-30 min)') === selectedFilter
    }
    if (groupMode === 'custom_folders') {
      return (cls?.custom_folder || cls?.folder || 'Unassigned') === selectedFilter
    }
    return true
  })

  if (recipes.length === 0 && folderOptions.length === 0) {
    return null
  }

  return (
    <section className="mx-auto max-w-5xl rounded-3xl border border-[#E5C9A8] bg-[#FFFDF8] p-5 shadow-sm sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="text-[11px] font-bold uppercase tracking-widest text-[#9E3B1F]">
            Auto-Organized Recipe Library
          </p>
          <h3 className="text-lg font-extrabold text-[#2D211B]">
            Your Folders &amp; Classifications ({recipes.length})
          </h3>
        </div>

        <div className="flex items-center gap-2">
          <input
            type="text"
            value={newFolderName}
            onChange={(e) => setNewFolderName(e.target.value)}
            placeholder="New custom folder..."
            className="rounded-xl border border-[#DEC9B2] bg-white px-3 py-1.5 text-xs text-[#2D211B] focus:border-[#9E3B1F] focus:outline-none"
          />
          <button
            type="button"
            onClick={() => void handleCreateFolder()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#9E3B1F] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#822F17]"
          >
            <FolderPlus className="h-3.5 w-3.5" />
            Add Folder
          </button>
        </div>
      </div>

      {/* Mode Tabs */}
      <div className="mt-4 flex flex-wrap gap-2 border-b border-[#EFE3D2] pb-3 text-xs font-semibold">
        {(
          [
            { id: 'all', label: 'All Recipes' },
            { id: 'dish_type', label: 'Sweet vs Savory' },
            { id: 'cooking_time', label: 'By Cooking Time' },
            { id: 'custom_folders', label: 'Custom Folders' },
          ] as const
        ).map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => {
              setGroupMode(tab.id)
              setSelectedFilter('ALL')
            }}
            className={`rounded-xl px-3 py-1.5 transition ${
              groupMode === tab.id
                ? 'bg-[#2D211B] text-white'
                : 'border border-[#DEC9B2] bg-white text-[#5B4538] hover:bg-[#FBF6EE]'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Sub-folder Pills */}
      {groupMode !== 'all' && (
        <div className="mt-3 flex flex-wrap gap-2 text-xs">
          <button
            type="button"
            onClick={() => setSelectedFilter('ALL')}
            className={`rounded-full px-3 py-1 font-semibold ${
              selectedFilter === 'ALL'
                ? 'bg-[#9E3B1F] text-white'
                : 'bg-[#FBF6EE] text-[#5B4538] hover:bg-[#F3E7D7]'
            }`}
          >
            All
          </button>
          {groupMode === 'dish_type' &&
            (['sweet', 'savory'] as const).map((dt) => (
              <button
                key={dt}
                type="button"
                onClick={() => setSelectedFilter(dt)}
                className={`rounded-full px-3 py-1 font-semibold capitalize ${
                  selectedFilter === dt
                    ? 'bg-[#9E3B1F] text-white'
                    : 'bg-[#FBF6EE] text-[#5B4538] hover:bg-[#F3E7D7]'
                }`}
              >
                {dt === 'sweet' ? 'Sweet' : 'Savory'}
              </button>
            ))}
          {groupMode === 'cooking_time' &&
            TIME_BUCKETS.map((tb) => (
              <button
                key={tb}
                type="button"
                onClick={() => setSelectedFilter(tb)}
                className={`rounded-full px-3 py-1 font-semibold ${
                  selectedFilter === tb
                    ? 'bg-[#9E3B1F] text-white'
                    : 'bg-[#FBF6EE] text-[#5B4538] hover:bg-[#F3E7D7]'
                }`}
              >
                {tb}
              </button>
            ))}
          {groupMode === 'custom_folders' &&
            folderOptions.map((fn) => (
              <button
                key={fn}
                type="button"
                onClick={() => setSelectedFilter(fn)}
                className={`inline-flex items-center gap-1 rounded-full px-3 py-1 font-semibold ${
                  selectedFilter === fn
                    ? 'bg-[#9E3B1F] text-white'
                    : 'bg-[#FBF6EE] text-[#5B4538] hover:bg-[#F3E7D7]'
                }`}
              >
                <Folder className="h-3 w-3" />
                {fn}
              </button>
            ))}
        </div>
      )}

      {error && (
        <div className="mt-3 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
          {error}
        </div>
      )}

      {/* Recipe Cards */}
      <div className="mt-4 grid gap-3 sm:grid-cols-2">
        {filteredRecipes.map((rec) => {
          const cls = rec.classification
          const dishType: DishType = cls?.dish_type || 'savory'
          const timeBucket: CookingTimeBucket =
            cls?.cooking_time_bucket || 'Medium (15-30 min)'
          const folderLabel = cls?.custom_folder || cls?.folder || 'Auto-Classifying...'
          const isBusy = busyId === rec.recipe_id

          return (
            <div
              key={rec.recipe_id}
              className="flex flex-col justify-between rounded-2xl border border-[#E7D4BC] bg-[#FBF6EE] p-4"
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => onSelectRecipe(rec.recipe_id)}
                    className="text-left text-sm font-bold text-[#2D211B] hover:text-[#9E3B1F]"
                  >
                    {rec.title}
                  </button>
                  <span className="shrink-0 rounded-full bg-white px-2 py-0.5 text-[10px] font-bold uppercase text-[#6B5447] border border-[#E7D4BC]">
                    {rec.status}
                  </span>
                </div>

                <div className="mt-2 flex flex-wrap gap-1.5 text-[11px] font-semibold">
                  <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-0.5 text-amber-900">
                    <Utensils className="h-3 w-3" />
                    {dishType === 'sweet' ? 'Sweet' : 'Savory'}
                  </span>
                  <span className="inline-flex items-center gap-1 rounded-full bg-white px-2.5 py-0.5 text-[#5B4538] border border-[#DEC9B2]">
                    <Clock className="h-3 w-3 text-[#9E3B1F]" />
                    {cls?.estimated_cook_minutes ? `~${cls.estimated_cook_minutes}m · ` : ''}
                    {timeBucket}
                  </span>
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-emerald-800 border border-emerald-200">
                    <Folder className="h-3 w-3" />
                    {folderLabel}
                  </span>
                  {cls?.user_overridden && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2 py-0.5 text-indigo-700">
                      <Sparkles className="h-2.5 w-2.5" />
                      Custom
                    </span>
                  )}
                </div>
              </div>

              {/* On-a-whim Override Controls */}
              <div className="mt-3 grid grid-cols-3 gap-1.5 border-t border-[#E7D4BC] pt-3 text-[11px]">
                <select
                  aria-label="Dish type"
                  disabled={isBusy}
                  value={dishType}
                  onChange={(e) =>
                    void handleOrganize(rec.recipe_id, {
                      dish_type: e.target.value as DishType,
                    })
                  }
                  className="rounded-lg border border-[#DEC9B2] bg-white px-2 py-1 font-medium text-[#2D211B]"
                >
                  <option value="sweet">Sweet</option>
                  <option value="savory">Savory</option>
                </select>

                <select
                  aria-label="Cooking time"
                  disabled={isBusy}
                  value={timeBucket}
                  onChange={(e) =>
                    void handleOrganize(rec.recipe_id, {
                      cooking_time_bucket: e.target.value as CookingTimeBucket,
                    })
                  }
                  className="rounded-lg border border-[#DEC9B2] bg-white px-2 py-1 font-medium text-[#2D211B]"
                >
                  {TIME_BUCKETS.map((tb) => (
                    <option key={tb} value={tb}>
                      {tb}
                    </option>
                  ))}
                </select>

                <select
                  aria-label="Folder"
                  disabled={isBusy}
                  value={cls?.custom_folder || ''}
                  onChange={(e) =>
                    void handleOrganize(rec.recipe_id, {
                      custom_folder: e.target.value,
                    })
                  }
                  className="rounded-lg border border-[#DEC9B2] bg-white px-2 py-1 font-medium text-[#2D211B]"
                >
                  <option value="">Auto Folder</option>
                  {folderOptions.map((fn) => (
                    <option key={fn} value={fn}>
                      {fn}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          )
        })}
      </div>
    </section>
  )
}
