import type {
  DemoBundle,
  MomentAnalysisCard,
  PanCheckResult,
  PipelineStage,
  PollyAudioResponse,
  PublishedRecipe,
  RecipeClassification,
  RecipeLibraryItem,
  VideoExtractionSummary,
} from './types'

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api'
const COGNITO_CLIENT_ID = import.meta.env.VITE_COGNITO_CLIENT_ID || ''
const COGNITO_REGION = import.meta.env.VITE_AWS_REGION || 'ap-south-1'
const COGNITO_STORAGE_KEY = 'andaaz_cognito_session'

export function isLiveAwsAuthEnabled(): boolean {
  return Boolean(import.meta.env.VITE_API_BASE_URL && COGNITO_CLIENT_ID)
}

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
  const saved = window.localStorage.getItem(COGNITO_STORAGE_KEY)
  if (saved) {
    try {
      const parsed = JSON.parse(saved) as AuthSession
      if (parsed?.token) return parsed
    } catch {
      // ignore malformed
    }
  }
  if (isLiveAwsAuthEnabled()) {
    return { mode: 'guest' }
  }
  let uid = window.localStorage.getItem('andaaz_family_id')
  if (!uid) {
    uid = `family_${Math.random().toString(36).slice(2, 10)}`
    window.localStorage.setItem('andaaz_family_id', uid)
  }
  return { mode: 'family', userId: uid, email: `${uid}@local` }
}

async function cognitoCall(target: string, body: Record<string, unknown>): Promise<Record<string, unknown>> {
  const res = await fetch(`https://cognito-idp.${COGNITO_REGION}.amazonaws.com/`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/x-amz-json-1.1',
      'X-Amz-Target': `AWSCognitoIdentityProviderService.${target}`,
    },
    body: JSON.stringify(body),
  })
  const data = (await res.json().catch(() => ({}))) as Record<string, unknown>
  if (!res.ok) {
    throw new Error(String(data.message || data.__type || `Cognito ${target} failed`))
  }
  return data
}

export async function cognitoSignUp(email: string, password: string): Promise<void> {
  await cognitoCall('SignUp', {
    ClientId: COGNITO_CLIENT_ID,
    Username: email,
    Password: password,
    UserAttributes: [{ Name: 'email', Value: email }],
  })
}

export async function cognitoConfirmSignUp(email: string, code: string): Promise<void> {
  await cognitoCall('ConfirmSignUp', {
    ClientId: COGNITO_CLIENT_ID,
    Username: email,
    ConfirmationCode: code,
  })
}

export async function cognitoSignIn(email: string, password: string): Promise<AuthSession> {
  const resp = await cognitoCall('InitiateAuth', {
    AuthFlow: 'USER_PASSWORD_AUTH',
    ClientId: COGNITO_CLIENT_ID,
    AuthParameters: { USERNAME: email, PASSWORD: password },
  })
  const auth = (resp.AuthenticationResult || {}) as Record<string, string>
  const idToken = auth.IdToken
  if (!idToken) {
    throw new Error('No ID token returned by Cognito')
  }
  let sub = email
  try {
    const payload = JSON.parse(atob(idToken.split('.')[1])) as Record<string, string>
    if (payload.sub) sub = payload.sub
  } catch {
    // fallback
  }
  const session: AuthSession = { mode: 'family', userId: sub, token: idToken, email }
  window.localStorage.setItem(COGNITO_STORAGE_KEY, JSON.stringify(session))
  return session
}

export function cognitoSignOut(): AuthSession {
  if (typeof window !== 'undefined') {
    window.localStorage.removeItem(COGNITO_STORAGE_KEY)
  }
  return getDefaultUploadSession()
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
  lang: 'en' | 'hi',
  isDemo: boolean
): Promise<PollyAudioResponse> {
  const url = isDemo
    ? `${API_BASE}/demo/audio`
    : `${API_BASE}/recipes/${encodeURIComponent(recipeId)}/audio`
  const res = await fetch(url, {
    method: 'POST',
    headers: buildHeaders(session),
    body: JSON.stringify({ lang }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || err.error || `Audio synthesis failed (${res.status})`)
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
    reference_object?: { name: string; volume_ml?: number; notes?: string }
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
  extraction_summary?: VideoExtractionSummary | null
  classification?: RecipeClassification | null
  pending_moment_ids: string[]
  moments: MomentAnalysisCard[]
  signed_urls: Record<string, string>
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

export async function fetchRecipesLibrary(
  session: AuthSession
): Promise<{ recipes: RecipeLibraryItem[]; custom_folders: string[] }> {
  const res = await fetch(`${API_BASE}/recipes`, {
    headers: buildHeaders(session, false),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || err.error || `Failed to load recipe library (${res.status})`)
  }
  return res.json()
}

export async function organizeRecipe(
  session: AuthSession,
  recipeId: string,
  payload: {
    dish_type?: 'sweet' | 'savory'
    cooking_time_bucket?: string
    estimated_cook_minutes?: number
    folder?: string
    custom_folder?: string
  }
): Promise<{ recipe_id: string; classification: RecipeClassification }> {
  const res = await fetch(`${API_BASE}/recipes/${encodeURIComponent(recipeId)}/organize`, {
    method: 'PATCH',
    headers: buildHeaders(session),
    body: JSON.stringify(payload),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || err.error || `Failed to organize recipe (${res.status})`)
  }
  return res.json()
}

export async function createCustomFolder(
  session: AuthSession,
  name: string
): Promise<{ custom_folders: string[] }> {
  const res = await fetch(`${API_BASE}/folders`, {
    method: 'POST',
    headers: buildHeaders(session),
    body: JSON.stringify({ name }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || err.error || `Failed to create folder (${res.status})`)
  }
  return res.json()
}
