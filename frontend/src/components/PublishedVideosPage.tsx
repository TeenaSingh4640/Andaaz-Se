import { useCallback, useEffect, useState } from 'react'
import {
  ChevronDown,
  FolderPlus,
  Loader2,
  Play,
  Search,
} from 'lucide-react'
import {
  createCustomFolder,
  fetchRecipeStatus,
  fetchRecipesLibrary,
  organizeRecipe,
  type AuthSession,
  type RecipeStatusResponse,
} from '../api'
import type {
  CookingTimeBucket,
  DishType,
  PublishedRecipe,
  RecipeLibraryItem,
  RecipeStep,
} from '../types'
import { PublishedRecipeView } from './PublishedRecipeView'

interface Props {
  session: AuthSession
  initialFilter?: {
    tab: 'dish_type' | 'cooking_time' | 'custom_folders'
    folder: string
  } | null
  onOpenPanCheck: (
    recipeId: string,
    step: RecipeStep,
    targetFrameUrl?: string | null
  ) => void
  onGoToUpload: () => void
}

type CategoryTab = 'dish_type' | 'cooking_time' | 'custom_folders'

const TIME_BUCKETS: Array<{ value: CookingTimeBucket; short: string }> = [
  { value: 'Quick (Under 15 min)', short: 'Quick' },
  { value: 'Medium (15-30 min)', short: 'Medium' },
  { value: 'Slow Cook (30+ min)', short: 'Slow Cook' },
]

function formatDurationMs(ms?: number): string {
  if (!ms) return 'Video'
  const s = Math.floor(ms / 1000)
  const mins = Math.floor(s / 60)
  const rem = s % 60
  return `${mins}:${rem.toString().padStart(2, '0')}`
}

const CARD_PALETTES = [
  { bg: 'bg-[#F6D3A5]', soup: '#B9541C' },
  { bg: 'bg-[#E9D1B1]', soup: '#8F5C38' },
  { bg: 'bg-[#F3D7B2]', soup: '#A56F3C' },
  { bg: 'bg-[#F7E2A8]', soup: '#D48A25' },
  { bg: 'bg-[#B9D1BD]', soup: '#244A33' },
  { bg: 'bg-[#D3DFB8]', soup: '#6D8546' },
]

export function PublishedVideosPage({
  session,
  initialFilter,
  onOpenPanCheck,
  onGoToUpload,
}: Props) {
  const [recipes, setRecipes] = useState<RecipeLibraryItem[]>([])
  const [customFolders, setCustomFolders] = useState<string[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [tab, setTab] = useState<CategoryTab>(initialFilter?.tab || 'dish_type')
  const [searchQuery, setSearchQuery] = useState('')
  const [reclassifyOpenId, setReclassifyOpenId] = useState<string | null>(null)
  const [newFolderName, setNewFolderName] = useState('')
  const [busyId, setBusyId] = useState<string | null>(null)

  const [openedRecipe, setOpenedRecipe] = useState<RecipeStatusResponse | null>(null)
  const [loadingDetail, setLoadingDetail] = useState(false)

  useEffect(() => {
    if (initialFilter) {
      setTab(initialFilter.tab)
    }
  }, [initialFilter])

  const loadLibrary = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await fetchRecipesLibrary(session)
      setRecipes(
        (data.recipes || []).filter((r) => r.status === 'PUBLISHED' || r.is_published)
      )
      setCustomFolders(data.custom_folders || [])
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load published videos')
    } finally {
      setLoading(false)
    }
  }, [session])

  useEffect(() => {
    void loadLibrary()
  }, [loadLibrary])

  async function handleCreateFolder() {
    const trimmed = newFolderName.trim()
    if (!trimmed) return
    setError(null)
    try {
      await createCustomFolder(session, trimmed)
      setNewFolderName('')
      setTab('custom_folders')
      await loadLibrary()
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
      await loadLibrary()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to move recipe')
    } finally {
      setBusyId(null)
    }
  }

  async function openPublishedVideo(recipeId: string) {
    setLoadingDetail(true)
    setError(null)
    try {
      const state = await fetchRecipeStatus(session, recipeId)
      setOpenedRecipe(state)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load published recipe')
    } finally {
      setLoadingDetail(false)
    }
  }

  if (openedRecipe && openedRecipe.recipe) {
    const pub = openedRecipe.recipe as PublishedRecipe
    return (
      <PublishedRecipeView
        session={session}
        recipe={pub}
        signedUrls={openedRecipe.signed_urls}
        classification={openedRecipe.classification}
        onBack={() => setOpenedRecipe(null)}
        backLabel="Published videos"
        onOpenPanCheck={(step, targetFrameUrl) =>
          onOpenPanCheck(pub.recipe_id, step, targetFrameUrl)
        }
      />
    )
  }

  const allCustomFolders = Array.from(
    new Set([
      ...customFolders,
      ...recipes
        .map((r) => r.classification?.custom_folder)
        .filter((x): x is string => Boolean(x)),
    ])
  )

  const filteredBySearch = recipes.filter((r) => {
    if (!searchQuery.trim()) return true
    const q = searchQuery.toLowerCase()
    return (
      r.title.toLowerCase().includes(q) ||
      (r.subtitle || '').toLowerCase().includes(q) ||
      (r.classification?.custom_folder || '').toLowerCase().includes(q)
    )
  })

  const groupedSections: Array<{
    title: string
    subtitle: string
    items: RecipeLibraryItem[]
  }> = (() => {
    if (tab === 'dish_type') {
      return [
        {
          title: 'Sweet',
          subtitle: 'Mithai and winter desserts',
          items: filteredBySearch.filter(
            (r) => (r.classification?.dish_type || 'savory') === 'sweet'
          ),
        },
        {
          title: 'Savory',
          subtitle: 'Saag, rotis and one-pot meals',
          items: filteredBySearch.filter(
            (r) => (r.classification?.dish_type || 'savory') === 'savory'
          ),
        },
      ]
    }
    if (tab === 'cooking_time') {
      return TIME_BUCKETS.map((tb) => ({
        title: tb.short,
        subtitle: tb.value,
        items: filteredBySearch.filter(
          (r) =>
            (r.classification?.cooking_time_bucket || 'Medium (15-30 min)') === tb.value
        ),
      }))
    }
    const groups = allCustomFolders.map((fn) => ({
      title: fn,
      subtitle: 'Custom folder',
      items: filteredBySearch.filter((r) => r.classification?.custom_folder === fn),
    }))
    groups.push({
      title: 'Auto-sorted',
      subtitle: 'Not assigned to a custom folder yet',
      items: filteredBySearch.filter((r) => !r.classification?.custom_folder),
    })
    return groups
  })()

  return (
    <div className="space-y-8" onClick={() => setReclassifyOpenId(null)}>
      {/* Header + Search */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-[11px] font-bold uppercase tracking-[0.14em] text-[#8B7361]">
            PUBLISHED VIDEOS · {filteredBySearch.length} SHOWN
          </p>
          <h2 className="font-display mt-1 text-4xl font-bold text-[#251811]">
            Dadi&apos;s winter kitchen
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#8B7361]" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search saag, laddu, halwa"
              className="w-64 rounded-full border border-[#E5D6C3] bg-white py-2 pl-9 pr-4 text-xs text-[#251811] placeholder:text-[#9C8878] focus:border-[#DF861D] focus:outline-none"
            />
          </div>
          {tab === 'custom_folders' && (
            <div className="flex items-center gap-1.5">
              <input
                type="text"
                value={newFolderName}
                onChange={(e) => setNewFolderName(e.target.value)}
                placeholder="New folder..."
                className="w-36 rounded-full border border-[#E5D6C3] bg-white px-3.5 py-2 text-xs focus:border-[#DF861D] focus:outline-none"
              />
              <button
                type="button"
                onClick={() => void handleCreateFolder()}
                className="inline-flex items-center gap-1 rounded-full bg-[#251811] px-3.5 py-2 text-xs font-bold text-white"
              >
                <FolderPlus className="h-3.5 w-3.5" />
                Add
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Category Tabs */}
      <div className="inline-flex items-center gap-1 rounded-full border border-[#E5D6C3] bg-[#F4ECDF] p-1 text-xs font-semibold">
        {(
          [
            { id: 'dish_type', label: 'Sweet and Savory' },
            { id: 'cooking_time', label: 'Cooking time' },
            { id: 'custom_folders', label: 'My folders' },
          ] as const
        ).map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setTab(t.id)}
            className={`rounded-full px-4 py-1.5 transition ${
              tab === t.id
                ? 'bg-[#251811] text-white shadow-xs'
                : 'text-[#5C483A] hover:text-[#251811]'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {error && (
        <div className="rounded-2xl bg-rose-50 px-4 py-3 text-xs text-rose-800 ring-1 ring-rose-200">
          {error}
        </div>
      )}

      {loading ? (
        <div className="flex items-center justify-center gap-2 py-20 text-sm text-[#6F5A4B]">
          <Loader2 className="h-5 w-5 animate-spin text-[#DF861D]" />
          Loading your recipes...
        </div>
      ) : recipes.length === 0 ? (
        <div className="rounded-3xl border border-[#E8DBC8] bg-white px-6 py-16 text-center">
          <h3 className="font-display text-2xl font-bold text-[#251811]">
            No published videos yet
          </h3>
          <p className="mt-1.5 text-xs text-[#6F5A4B]">
            Upload cooking videos and they will appear here sorted into Sweet, Savory, and Cooking
            Time folders.
          </p>
          <button
            type="button"
            onClick={onGoToUpload}
            className="mt-5 rounded-full bg-[#251811] px-5 py-2.5 text-xs font-bold text-white hover:bg-[#3A271C]"
          >
            Upload videos
          </button>
        </div>
      ) : (
        <div className="space-y-10">
          {groupedSections.map((sec) => (
            <section key={sec.title} className="space-y-4">
              <div className="flex items-baseline gap-3">
                <h3 className="font-display text-2xl font-bold text-[#251811]">
                  {sec.title}
                </h3>
                <span className="text-xs text-[#8B7361]">{sec.subtitle}</span>
              </div>

              {sec.items.length === 0 ? (
                <p className="rounded-2xl border border-dashed border-[#E5D6C3] py-8 text-center text-xs text-[#8B7361]">
                  No videos in {sec.title} yet.
                </p>
              ) : (
                <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
                  {sec.items.map((rec, idx) => {
                    const palette = CARD_PALETTES[idx % CARD_PALETTES.length]
                    const cls = rec.classification
                    const dishType: DishType = cls?.dish_type || 'savory'
                    const timeBucket: CookingTimeBucket =
                      cls?.cooking_time_bucket || 'Medium (15-30 min)'
                    const shortTime =
                      TIME_BUCKETS.find((t) => t.value === timeBucket)?.short || 'Medium'
                    const folderLabel =
                      cls?.custom_folder || (dishType === 'sweet' ? 'Sweet' : 'Savory')
                    const isPopoverOpen = reclassifyOpenId === rec.recipe_id
                    const isBusy = busyId === rec.recipe_id || loadingDetail

                    return (
                      <article
                        key={rec.recipe_id}
                        className="relative flex flex-col justify-between rounded-3xl border border-[#E8DBC8] bg-white shadow-2xs transition hover:border-[#DF861D]"
                      >
                        {/* Pastel Bowl Illustration Header */}
                        <div
                          onClick={() => void openPublishedVideo(rec.recipe_id)}
                          className={`relative flex h-40 cursor-pointer items-center justify-center rounded-t-3xl ${palette.bg}`}
                        >
                          <svg viewBox="0 0 120 80" className="h-24 w-32">
                            <path
                              d="M38 14c0 4 2 5 2 9"
                              stroke="white"
                              strokeOpacity="0.65"
                              strokeWidth="2.5"
                              strokeLinecap="round"
                              fill="none"
                            />
                            <path
                              d="M58 10c0 4 2 5 2 9"
                              stroke="white"
                              strokeOpacity="0.65"
                              strokeWidth="2.5"
                              strokeLinecap="round"
                              fill="none"
                            />
                            <path
                              d="M22 40h76c0 18-16 30-38 30S22 58 22 40Z"
                              fill="#FFFFFF"
                            />
                            <ellipse cx="60" cy="40" rx="35" ry="9" fill={palette.soup} />
                          </svg>

                          <span className="absolute bottom-3 left-3 rounded-full bg-[#251811] px-2.5 py-0.5 font-mono text-[10px] font-bold text-white">
                            {formatDurationMs(rec.extraction_summary?.duration_ms)}
                          </span>

                          <button
                            type="button"
                            aria-label={`Open ${rec.title}`}
                            className="absolute bottom-3 right-3 flex h-8 w-8 items-center justify-center rounded-full bg-white text-[#251811] shadow-sm transition hover:scale-105"
                          >
                            <Play className="ml-0.5 h-3.5 w-3.5 fill-current" />
                          </button>
                        </div>

                        {/* Card Body */}
                        <div className="flex flex-1 flex-col justify-between p-4">
                          <div>
                            <div className="flex flex-wrap gap-1.5 text-[10px] font-bold">
                              <span
                                className={`rounded-full px-2.5 py-0.5 ${
                                  dishType === 'sweet'
                                    ? 'bg-[#FAF0DC] text-[#9A5B13]'
                                    : 'bg-[#E3EFE6] text-[#244232]'
                                }`}
                              >
                                {dishType === 'sweet' ? 'Sweet' : 'Savory'}
                              </span>
                              <span className="rounded-full bg-[#F4ECDF] px-2.5 py-0.5 text-[#5C483A]">
                                {shortTime}
                                {cls?.estimated_cook_minutes
                                  ? ` · ${cls.estimated_cook_minutes} min`
                                  : ''}
                              </span>
                            </div>

                            <button
                              type="button"
                              onClick={() => void openPublishedVideo(rec.recipe_id)}
                              className="font-display mt-2.5 block text-left text-lg font-bold leading-snug text-[#251811] hover:text-[#C86E12]"
                            >
                              {rec.title}
                            </button>
                            {rec.subtitle && (
                              <p className="mt-1 line-clamp-1 text-xs text-[#8B7361]">
                                {rec.subtitle}
                              </p>
                            )}
                          </div>

                          {/* Card Footer + Reclassify Trigger */}
                          <div className="mt-4 flex items-center justify-between border-t border-[#F3E7D7] pt-3">
                            <span className="truncate text-[11px] font-medium text-[#6F5A4B]">
                              {folderLabel}
                            </span>
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={(e) => {
                                e.stopPropagation()
                                setReclassifyOpenId(isPopoverOpen ? null : rec.recipe_id)
                              }}
                              className="inline-flex items-center gap-1 rounded-full border border-[#DECBB4] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#251811] hover:bg-[#FAF5ED]"
                            >
                              Reclassify
                              <ChevronDown className="h-3 w-3" />
                            </button>
                          </div>
                        </div>

                        {/* Dark Espresso Reclassify Popover */}
                        {isPopoverOpen && (
                          <div
                            onClick={(e) => e.stopPropagation()}
                            className="absolute bottom-14 right-3 z-20 w-56 rounded-2xl bg-[#251811] p-3.5 text-white shadow-xl"
                          >
                            <p className="text-[9px] font-bold uppercase tracking-wider text-[#9C8878]">
                              Taste
                            </p>
                            <div className="mt-1.5 grid grid-cols-2 gap-1.5">
                              {(['sweet', 'savory'] as const).map((dt) => (
                                <button
                                  key={dt}
                                  type="button"
                                  onClick={() =>
                                    void handleOrganize(rec.recipe_id, { dish_type: dt })
                                  }
                                  className={`rounded-full py-1 text-xs font-bold capitalize transition ${
                                    dishType === dt
                                      ? 'bg-[#F5E6CD] text-[#251811]'
                                      : 'border border-[#4F392C] text-[#E8DBC8] hover:border-[#DF861D]'
                                  }`}
                                >
                                  {dt}
                                </button>
                              ))}
                            </div>

                            <p className="mt-3 text-[9px] font-bold uppercase tracking-wider text-[#9C8878]">
                              Cooking time
                            </p>
                            <div className="mt-1.5 flex flex-wrap gap-1.5">
                              {TIME_BUCKETS.map((tb) => (
                                <button
                                  key={tb.value}
                                  type="button"
                                  onClick={() =>
                                    void handleOrganize(rec.recipe_id, {
                                      cooking_time_bucket: tb.value,
                                    })
                                  }
                                  className={`rounded-full px-2.5 py-1 text-[11px] font-bold transition ${
                                    timeBucket === tb.value
                                      ? 'bg-[#F5E6CD] text-[#251811]'
                                      : 'border border-[#4F392C] text-[#E8DBC8] hover:border-[#DF861D]'
                                  }`}
                                >
                                  {tb.short}
                                </button>
                              ))}
                            </div>

                            <div className="mt-3 border-t border-[#3E2B20] pt-2.5">
                              <select
                                aria-label="Move to folder"
                                value={cls?.custom_folder || ''}
                                onChange={(e) => {
                                  void handleOrganize(rec.recipe_id, {
                                    custom_folder: e.target.value,
                                  })
                                  setReclassifyOpenId(null)
                                }}
                                className="w-full rounded-xl bg-[#36241A] px-2.5 py-1.5 text-xs font-medium text-[#F5E6CD] focus:outline-none"
                              >
                                <option value="">Move to folder…</option>
                                {allCustomFolders.map((fn) => (
                                  <option key={fn} value={fn}>
                                    {fn}
                                  </option>
                                ))}
                              </select>
                            </div>
                          </div>
                        )}
                      </article>
                    )
                  })}
                </div>
              )}
            </section>
          ))}
        </div>
      )}
    </div>
  )
}
