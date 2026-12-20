import type {
  DemoBundle,
  MomentAnalysisCard,
  PanCheckResult,
  PipelineStage,
  PollyAudioResponse,
  PublishedRecipe,
  RecipeLibraryItem,
  VideoExtractionSummary,
} from './types'

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api'

export interface AuthSession {
  mode: 'guest' | 'family'
  userId?: string
  token?: string
  email?: string
}

export function getDefaultUploadSession(): AuthSession {
  if (typeof window === 'undefined') {
    return { mode: 'family', userId: 'family_local' }
  }
  let uid = window.localStorage.getItem('andaaz_family_id')
  if (!uid) {
    uid = `family_${Math.random().toString(36).slice(2, 10)}`
    window.localStorage.setItem('andaaz_family_id', uid)
  }
  return { mode: 'family', userId: uid, email: `${uid}@local` }
}

function buildHeaders(session: AuthSession, includeJson = true): HeadersInit {
  const headers: Record<string, string> = {}
  if (includeJson) {
    headers['Content-Type'] = 'application/json'
  }
  if (session.mode === 'family') {
    if (session.token) {
      headers['Authorization'] = `Bearer ${session.token}`
    } else if (session.userId) {
      headers['x-demo-user-id'] = session.userId
    }
  }
  return headers
}

export function resolveMediaUrl(
  key: string | null | undefined,
  signedUrls?: Record<string, string>
): string | null {
  if (!key) return null
  if (signedUrls && signedUrls[key]) {
    return signedUrls[key]
  }
  if (key.startsWith('demo/media/')) {
    return `${API_BASE}/${key}`
  }
  return null
}

export async function fetchDemoBundle(): Promise<DemoBundle> {
  const res = await fetch(`${API_BASE}/demo/recipe`)
  if (!res.ok) {
    throw new Error(`Failed to fetch sample video recipe (${res.status})`)
  }
  return res.json()
}

export async function requestRecipeAudio(
  session: AuthSession,
  recipeId: string,
  lang: 'hinglish' | 'english' | 'en' | 'hi',
  isDemo: boolean,
  options?: {
    scope?: 'full' | 'overview' | 'step' | 'review'
    stepIndex?: number
    momentId?: string
    speed?: number
  }
): Promise<PollyAudioResponse> {
  const url = isDemo
    ? `${API_BASE}/demo/audio`
    : `${API_BASE}/recipes/${encodeURIComponent(recipeId)}/audio`
  const res = await fetch(url, {
    method: 'POST',
    headers: buildHeaders(session),
    body: JSON.stringify({
      lang,
      scope: options?.scope || 'full',
      step_index: options?.stepIndex ?? null,
      moment_id: options?.momentId ?? null,
      speed: options?.speed ?? 1.0,
    }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || err.error || `Audio synthesis failed (${res.status})`)
  }
  return res.json()
}

export async function requestStepAudio(
  session: AuthSession,
  recipeId: string,
  stepIndex: number,
  lang: 'hinglish' | 'english' | 'en' | 'hi' = 'hinglish',
  speed = 1.0
): Promise<PollyAudioResponse> {
  const res = await fetch(
    `${API_BASE}/recipes/${encodeURIComponent(recipeId)}/steps/${stepIndex}/audio?lang=${encodeURIComponent(
      lang
    )}&speed=${encodeURIComponent(String(speed))}`,
    {
      method: 'GET',
      headers: buildHeaders(session, false),
    }
  )
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || err.error || `Step audio synthesis failed (${res.status})`)
  }
  return res.json()
}

export async function runPanCheck(
  session: AuthSession,
  recipeId: string,
  stepId: string,
  imageBase64: string,
  imageFormat = 'jpeg'
): Promise<PanCheckResult> {
  const res = await fetch(
    `${API_BASE}/recipes/${encodeURIComponent(recipeId)}/steps/${encodeURIComponent(stepId)}/pan-check`,
    {
      method: 'POST',
      headers: buildHeaders(session),
      body: JSON.stringify({ image_base64: imageBase64, image_format: imageFormat }),
    }
  )
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || err.error || `Pan-Check failed (${res.status})`)
  }
  return res.json()
}

export async function createUploadPresign(
  session: AuthSession,
  payload: {
    title: string
    filename: string
    content_type: string
    consent_given: boolean
    reference_object?: {
      name: string
      volume_ml?: number
      notes?: string
      bbox_norm?: number[]
      expected_cm?: number
    }
    anchor_weights: Array<{ ingredient: string; total_amount: number; unit: string }>
  }
): Promise<{ recipe_id: string; video_key: string; upload_url: string }> {
  const res = await fetch(`${API_BASE}/recipes/upload-url`, {
    method: 'POST',
    headers: buildHeaders(session),
    body: JSON.stringify(payload),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || err.error || `Upload presign failed (${res.status})`)
  }
  return res.json()
}

export async function uploadVideoToUrl(
  session: AuthSession,
  uploadUrl: string,
  file: File
): Promise<void> {
  const isLocal = uploadUrl.startsWith('/api/local-upload/')
  const headers: Record<string, string> = {
    'Content-Type': file.type || 'video/mp4',
  }
  if (isLocal && session.mode === 'family') {
    if (session.token) headers['Authorization'] = `Bearer ${session.token}`
    else if (session.userId) headers['x-demo-user-id'] = session.userId
  }
  const res = await fetch(uploadUrl, {
    method: 'PUT',
    headers,
    body: file,
  })
  if (!res.ok) {
    throw new Error(`Video upload failed (${res.status})`)
  }
}

export async function startRecipePipeline(
  session: AuthSession,
  recipeId: string,
  background = true
): Promise<{ recipe_id: string; status: string; stages?: PipelineStage[] }> {
  const res = await fetch(
    `${API_BASE}/recipes/${encodeURIComponent(recipeId)}/start?background=${background ? 'true' : 'false'}`,
    {
      method: 'POST',
      headers: buildHeaders(session),
    }
  )
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || err.error || `Failed to start pipeline (${res.status})`)
  }
  return res.json()
}

export interface RecipeStatusResponse {
  recipe: PublishedRecipe | Record<string, unknown>
  status: string
  error?: string | null
  stages: PipelineStage[]
  video_key?: string | null
  extraction_summary?: VideoExtractionSummary | null
  pending_moment_ids: string[]
  moments: MomentAnalysisCard[]
  signed_urls: Record<string, string>
}

export async function fetchRecipeLibrary(
  session: AuthSession
): Promise<{ recipes: RecipeLibraryItem[] }> {
  const res = await fetch(`${API_BASE}/recipes`, {
    headers: buildHeaders(session, false),
  })
  if (!res.ok) {
    throw new Error(`Failed to fetch recipe library (${res.status})`)
  }
  return res.json()
}

export function subscribeToRecipeStream(
  session: AuthSession,
  recipeId: string,
  onUpdate: (data: RecipeStatusResponse) => void,
  onError: (msg: string) => void
): () => void {
  let cancelled = false
  let fallbackTimer: ReturnType<typeof globalThis.setInterval> | undefined

  const startPollingFallback = () => {
    if (fallbackTimer !== undefined || cancelled) return
    const pollOnce = () => {
      void fetchRecipeStatus(session, recipeId)
        .then((next) => {
          if (cancelled) return
          onUpdate(next)
          if (
            next.status === 'PUBLISHED' ||
            next.status === 'AWAITING_HUMAN_REVIEW' ||
            next.status === 'FAILED'
          ) {
            if (fallbackTimer !== undefined) globalThis.clearInterval(fallbackTimer)
          }
        })
        .catch((err) => {
          if (!cancelled) {
            onError(err instanceof Error ? err.message : 'Status polling error')
          }
        })
    }
    pollOnce()
    fallbackTimer = globalThis.setInterval(pollOnce, 1200)
  }

  if (typeof window !== 'undefined' && typeof EventSource !== 'undefined') {
    const uidParam = session.userId ? `?uid=${encodeURIComponent(session.userId)}` : ''
    const es = new EventSource(
      `${API_BASE}/recipes/${encodeURIComponent(recipeId)}/stream${uidParam}`
    )
    es.onmessage = (evt) => {
      try {
        const parsed = JSON.parse(evt.data) as RecipeStatusResponse
        onUpdate(parsed)
        if (
          parsed.status === 'PUBLISHED' ||
          parsed.status === 'AWAITING_HUMAN_REVIEW' ||
          parsed.status === 'FAILED'
        ) {
          es.close()
        }
      } catch {
        // Ignore malformed heartbeat chunk
      }
    }
    es.onerror = () => {
      es.close()
      startPollingFallback()
    }
    return () => {
      cancelled = true
      es.close()
      if (fallbackTimer !== undefined) globalThis.clearInterval(fallbackTimer)
    }
  }

  startPollingFallback()
  return () => {
    cancelled = true
    if (fallbackTimer !== undefined) globalThis.clearInterval(fallbackTimer)
  }
}

export async function fetchRecipeStatus(
  session: AuthSession,
  recipeId: string
): Promise<RecipeStatusResponse> {
  const res = await fetch(`${API_BASE}/recipes/${encodeURIComponent(recipeId)}`, {
    headers: buildHeaders(session, false),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || err.error || `Failed to load recipe (${res.status})`)
  }
  return res.json()
}

export async function submitHitlConfirmation(
  session: AuthSession,
  recipeId: string,
  momentId: string,
  body: {
    moment_id: string
    confirmed_min: number
    confirmed_max: number
    unit: string
    ask_dadi_note?: string
    save_as_dadi_unit?: string
    confirmed_by: string
  }
): Promise<{ workflow_resumed: boolean; remaining_pending: string[] }> {
  const res = await fetch(
    `${API_BASE}/recipes/${encodeURIComponent(recipeId)}/moments/${encodeURIComponent(momentId)}/confirm`,
    {
      method: 'POST',
      headers: buildHeaders(session),
      body: JSON.stringify(body),
    }
  )
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || err.error || `Confirmation failed (${res.status})`)
  }
  return res.json()
}

export async function deleteRecipeData(
  session: AuthSession,
  recipeId: string
): Promise<{ deleted: boolean }> {
  const res = await fetch(`${API_BASE}/recipes/${encodeURIComponent(recipeId)}`, {
    method: 'DELETE',
    headers: buildHeaders(session, false),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || err.error || `Delete failed (${res.status})`)
  }
  return res.json()
}
