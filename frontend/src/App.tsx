import { useState } from 'react'
import { ArrowLeft, Loader2 } from 'lucide-react'
import {
  fetchDemoBundle,
  getDefaultUploadSession,
  isLiveAwsAuthEnabled,
  type AuthSession,
} from './api'
import { CognitoAuthModal } from './components/CognitoAuthModal'
import { PanCheckModal } from './components/PanCheckModal'
import { PublishedRecipeView } from './components/PublishedRecipeView'
import { PublishedVideosPage } from './components/PublishedVideosPage'
import { UploadFlow } from './components/UploadFlow'
import type { DemoBundle, RecipeStep } from './types'

export function App() {
  const [session, setSession] = useState<AuthSession>(() => getDefaultUploadSession())
  const [authModalOpen, setAuthModalOpen] = useState(false)
  const [activePage, setActivePage] = useState<'upload' | 'published'>('upload')
  const [publishedFilter, setPublishedFilter] = useState<{
    tab: 'dish_type' | 'cooking_time' | 'custom_folders'
    folder: string
  } | null>(null)
  const [sampleBundle, setSampleBundle] = useState<DemoBundle | null>(null)
  const [loadingSample, setLoadingSample] = useState(false)
  const [sampleError, setSampleError] = useState<string | null>(null)
  const [panCheckTarget, setPanCheckTarget] = useState<{
    recipeId: string
    step: RecipeStep
    targetFrameUrl?: string | null
  } | null>(null)

  async function openSampleVideo() {
    setLoadingSample(true)
    setSampleError(null)
    try {
      const data = await fetchDemoBundle()
      setSampleBundle(data)
    } catch (err) {
      setSampleError(err instanceof Error ? err.message : 'Unable to load sample video')
    } finally {
      setLoadingSample(false)
    }
  }

  function navigateToPublishedFolder(
    tab: 'dish_type' | 'cooking_time' | 'custom_folders',
    folder: string
  ) {
    setPublishedFilter({ tab, folder })
    setSampleBundle(null)
    setActivePage('published')
  }

  return (
    <div className="min-h-screen bg-[#FBF6EC] text-[#251811]">
      {/* Header matching design system */}
      <header className="sticky top-0 z-30 border-b border-[#EBDCCB] bg-[#FBF6EC]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          {/* Brand Lockup */}
          <button
            type="button"
            onClick={() => {
              setSampleBundle(null)
              setActivePage('upload')
            }}
            className="flex items-center gap-3 text-left"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#DF861D] text-white shadow-xs">
              <svg
                viewBox="0 0 24 24"
                className="h-5 w-5"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M8 4c0 1.5 1 2 1 3.5" />
                <path d="M12 3c0 1.5 1 2 1 3.5" />
                <path d="M16 4c0 1.5 1 2 1 3.5" />
                <path d="M4 11h16v2a7 7 0 0 1-7 7h-2a7 7 0 0 1-7-7v-2Z" fill="currentColor" fillOpacity="0.25" />
              </svg>
            </div>
            <div>
              <h1 className="font-display text-lg font-bold leading-none text-[#251811]">
                Andaaz Se
              </h1>
              <p className="mt-0.5 text-[9px] font-bold uppercase tracking-[0.14em] text-[#8B7361]">
                WINTER RECIPES FROM DADI
              </p>
            </div>
          </button>

          {/* Center Pill Nav */}
          <nav className="flex items-center gap-1 rounded-full border border-[#E5D6C3] bg-[#F4ECDF] p-1 text-xs font-semibold">
            <button
              type="button"
              onClick={() => {
                setSampleBundle(null)
                setActivePage('upload')
              }}
              className={`rounded-full px-4 py-1.5 transition ${
                !sampleBundle && activePage === 'upload'
                  ? 'bg-[#251811] text-white shadow-xs'
                  : 'text-[#5C483A] hover:text-[#251811]'
              }`}
            >
              Upload
            </button>
            <button
              type="button"
              onClick={() => {
                setSampleBundle(null)
                setPublishedFilter(null)
                setActivePage('published')
              }}
              className={`rounded-full px-4 py-1.5 transition ${
                !sampleBundle && activePage === 'published'
                  ? 'bg-[#251811] text-white shadow-xs'
                  : 'text-[#5C483A] hover:text-[#251811]'
              }`}
            >
              Published videos
            </button>
          </nav>

          {/* Right Demo Pill + Avatar */}
          <div className="flex items-center gap-2.5">
            {sampleBundle ? (
              <button
                type="button"
                onClick={() => setSampleBundle(null)}
                className="inline-flex items-center gap-1.5 rounded-full border border-[#DECBB4] bg-white px-4 py-1.5 text-xs font-semibold text-[#251811] hover:bg-[#F4ECDF]"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                Back to upload
              </button>
            ) : (
              <button
                type="button"
                disabled={loadingSample}
                onClick={() => void openSampleVideo()}
                className="inline-flex items-center gap-1.5 rounded-full bg-[#DF861D] px-4 py-1.5 text-xs font-bold text-white shadow-xs transition hover:bg-[#C97514] disabled:opacity-60"
              >
                {loadingSample && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                Public demo · Gajar Ka Halwa
              </button>
            )}
            {isLiveAwsAuthEnabled() && !session.token ? (
              <button
                type="button"
                onClick={() => setAuthModalOpen(true)}
                className="rounded-full border border-[#251811] bg-[#251811] px-3.5 py-1.5 text-xs font-bold text-white hover:bg-[#3A271C]"
              >
                Sign in
              </button>
            ) : (
              <button
                type="button"
                onClick={() => isLiveAwsAuthEnabled() && setAuthModalOpen(true)}
                title={session.email || 'Family User'}
                className="flex h-8 w-8 items-center justify-center rounded-full bg-[#244232] text-xs font-bold text-white"
              >
                {(session.email?.[0] || session.userId?.[0] || 'P').toUpperCase()}
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
        {sampleError && (
          <div className="mb-6 rounded-2xl bg-rose-50 px-4 py-3 text-xs font-medium text-rose-800 ring-1 ring-rose-200">
            {sampleError}
          </div>
        )}

        {!sampleBundle ? (
          activePage === 'published' ? (
            <PublishedVideosPage
              session={session}
              initialFilter={publishedFilter}
              onOpenPanCheck={(recipeId, step, targetFrameUrl) =>
                setPanCheckTarget({ recipeId, step, targetFrameUrl })
              }
              onGoToUpload={() => setActivePage('upload')}
            />
          ) : (
            <UploadFlow
              session={session}
              onOpenDemo={() => void openSampleVideo()}
              onOpenFolder={navigateToPublishedFolder}
              onOpenPublishedList={() => {
                setPublishedFilter(null)
                setActivePage('published')
              }}
              onOpenPanCheck={(recipeId, step, targetFrameUrl) =>
                setPanCheckTarget({ recipeId, step, targetFrameUrl })
              }
            />
          )
        ) : (
          <PublishedRecipeView
            session={session}
            recipe={sampleBundle.recipe}
            onBack={() => setSampleBundle(null)}
            backLabel="Upload"
            onOpenPanCheck={(step, targetFrameUrl) =>
              setPanCheckTarget({
                recipeId: sampleBundle.recipe.recipe_id,
                step,
                targetFrameUrl,
              })
            }
          />
        )}
      </main>

      {panCheckTarget && (
        <PanCheckModal
          session={session}
          recipeId={panCheckTarget.recipeId}
          step={panCheckTarget.step}
          targetFrameUrl={panCheckTarget.targetFrameUrl}
          onClose={() => setPanCheckTarget(null)}
        />
      )}

      {authModalOpen && (
        <CognitoAuthModal
          session={session}
          onSessionChange={setSession}
          onClose={() => setAuthModalOpen(false)}
        />
      )}
    </div>
  )
}

export default App
