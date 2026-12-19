import { useState } from 'react'
import { Loader2, LogOut, X } from 'lucide-react'
import {
  cognitoConfirmSignUp,
  cognitoSignIn,
  cognitoSignOut,
  cognitoSignUp,
  type AuthSession,
} from '../api'

interface Props {
  session: AuthSession
  onSessionChange: (next: AuthSession) => void
  onClose: () => void
}

export function CognitoAuthModal({ session, onSessionChange, onClose }: Props) {
  const [mode, setMode] = useState<'signin' | 'signup' | 'confirm'>('signin')
  const [email, setEmail] = useState(session.email || '')
  const [password, setPassword] = useState('')
  const [code, setCode] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [info, setInfo] = useState<string | null>(null)

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setLoading(true)
    setError(null)
    setInfo(null)
    try {
      if (mode === 'signin') {
        const next = await cognitoSignIn(email.trim(), password)
        onSessionChange(next)
        onClose()
      } else if (mode === 'signup') {
        await cognitoSignUp(email.trim(), password)
        setInfo('Verification code sent to your email. Enter it below.')
        setMode('confirm')
      } else {
        await cognitoConfirmSignUp(email.trim(), code.trim())
        const next = await cognitoSignIn(email.trim(), password)
        onSessionChange(next)
        onClose()
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#251811]/75 p-4 backdrop-blur-xs">
      <div className="w-full max-w-md rounded-3xl bg-[#FBF6EC] p-6 shadow-2xl ring-1 ring-[#E8DBC8]">
        <div className="flex items-start justify-between gap-3">
          <div>
            <p className="text-[11px] font-bold uppercase tracking-[0.14em] text-[#C86E12]">
              Family Account (AWS Cognito)
            </p>
            <h3 className="font-display mt-1 text-2xl font-bold text-[#251811]">
              {session.token
                ? 'Signed in'
                : mode === 'signin'
                ? 'Sign in to upload'
                : mode === 'signup'
                ? 'Create family account'
                : 'Verify your email'}
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-full border border-[#DECBB4] bg-white p-1.5 text-[#5C483A] hover:bg-[#F4ECDF]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {session.token ? (
          <div className="mt-5 space-y-4">
            <div className="rounded-2xl border border-[#E8DBC8] bg-white p-4 text-xs">
              <p className="text-[#8B7361]">Signed in as</p>
              <p className="mt-0.5 font-bold text-[#251811]">{session.email}</p>
            </div>
            <button
              type="button"
              onClick={() => {
                onSessionChange(cognitoSignOut())
                onClose()
              }}
              className="inline-flex w-full items-center justify-center gap-2 rounded-full border border-rose-200 bg-rose-50 py-2.5 text-xs font-bold text-rose-800 hover:bg-rose-100"
            >
              <LogOut className="h-3.5 w-3.5" />
              Sign out
            </button>
          </div>
        ) : (
          <form onSubmit={(e) => void handleSubmit(e)} className="mt-5 space-y-3">
            <label className="block text-xs font-semibold text-[#5C483A]">
              Email
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                className="mt-1 w-full rounded-xl border border-[#DECBB4] bg-white px-3.5 py-2 text-sm text-[#251811] focus:border-[#DF861D] focus:outline-none"
              />
            </label>

            {mode !== 'confirm' && (
              <label className="block text-xs font-semibold text-[#5C483A]">
                Password
                <input
                  type="password"
                  required
                  minLength={8}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Min 8 chars, upper + lower + number"
                  className="mt-1 w-full rounded-xl border border-[#DECBB4] bg-white px-3.5 py-2 text-sm text-[#251811] focus:border-[#DF861D] focus:outline-none"
                />
              </label>
            )}

            {mode === 'confirm' && (
              <label className="block text-xs font-semibold text-[#5C483A]">
                Verification code
                <input
                  type="text"
                  required
                  value={code}
                  onChange={(e) => setCode(e.target.value)}
                  placeholder="6-digit code from email"
                  className="mt-1 w-full rounded-xl border border-[#DECBB4] bg-white px-3.5 py-2 text-sm text-[#251811] focus:border-[#DF861D] focus:outline-none"
                />
              </label>
            )}

            {info && (
              <p className="rounded-xl bg-[#F5E6CD] px-3 py-2 text-xs text-[#9A5B13]">
                {info}
              </p>
            )}
            {error && (
              <p className="rounded-xl bg-rose-50 px-3 py-2 text-xs text-rose-800">
                {error}
              </p>
            )}

            <button
              type="submit"
              disabled={loading}
              className="inline-flex w-full items-center justify-center gap-2 rounded-full bg-[#251811] py-2.5 text-xs font-bold text-white hover:bg-[#3A271C] disabled:opacity-60"
            >
              {loading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              {mode === 'signin'
                ? 'Sign in'
                : mode === 'signup'
                ? 'Create account'
                : 'Verify & sign in'}
            </button>

            <div className="flex justify-between pt-1 text-[11px] font-semibold text-[#8B7361]">
              {mode === 'signin' ? (
                <button
                  type="button"
                  onClick={() => setMode('signup')}
                  className="hover:text-[#251811]"
                >
                  New here? Create account
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => setMode('signin')}
                  className="hover:text-[#251811]"
                >
                  Already have an account? Sign in
                </button>
              )}
            </div>
          </form>
        )}
      </div>
    </div>
  )
}
