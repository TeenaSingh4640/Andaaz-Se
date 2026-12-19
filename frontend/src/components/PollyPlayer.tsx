import { useState } from 'react'
import { Loader2, Pause, Play } from 'lucide-react'
import { requestRecipeAudio, type AuthSession } from '../api'

interface Props {
  session: AuthSession
  recipeId: string
  isDemo: boolean
}

export function PollyPlayer({ session, recipeId, isDemo }: Props) {
  const [lang, setLang] = useState<'en' | 'hi'>('en')
  const [loading, setLoading] = useState(false)
  const [activeAudioUrl, setActiveAudioUrl] = useState<string | null>(null)
  const [speaking, setSpeaking] = useState(false)
  const [error, setError] = useState<string | null>(null)

  function stopPlayback() {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel()
    }
    setActiveAudioUrl(null)
    setSpeaking(false)
  }

  async function handleListen(targetLang: 'en' | 'hi') {
    setLang(targetLang)
    if (speaking) {
      stopPlayback()
      return
    }
    setLoading(true)
    setError(null)
    try {
      const res = await requestRecipeAudio(session, recipeId, targetLang, isDemo)
      if (res.mode === 'polly_s3' && res.audio_url) {
        setActiveAudioUrl(res.audio_url)
        setSpeaking(true)
      } else if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        const utter = new SpeechSynthesisUtterance(res.script)
        utter.lang = targetLang === 'hi' ? 'hi-IN' : 'en-IN'
        utter.rate = 0.96
        utter.onend = () => setSpeaking(false)
        setSpeaking(true)
        window.speechSynthesis.speak(utter)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to generate audio')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="rounded-3xl border border-[#E8DBC8] bg-white p-5 shadow-2xs">
      <div className="flex items-center justify-between gap-2">
        <h4 className="font-display text-base font-bold text-[#251811]">
          Hands-free narration
        </h4>
        <div className="flex items-center rounded-full border border-[#E5D6C3] bg-[#F4ECDF] p-0.5 text-[11px] font-bold">
          <button
            type="button"
            onClick={() => {
              stopPlayback()
              setLang('en')
            }}
            className={`rounded-full px-2.5 py-0.5 transition ${
              lang === 'en' ? 'bg-[#251811] text-white' : 'text-[#5C483A]'
            }`}
          >
            EN
          </button>
          <button
            type="button"
            onClick={() => {
              stopPlayback()
              setLang('hi')
            }}
            className={`rounded-full px-2.5 py-0.5 transition ${
              lang === 'hi' ? 'bg-[#251811] text-white' : 'text-[#5C483A]'
            }`}
          >
            हिं
          </button>
        </div>
      </div>

      <div className="mt-4 flex items-center gap-3.5">
        <button
          type="button"
          disabled={loading}
          onClick={() => void handleListen(lang)}
          className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-[#DF861D] text-white shadow-xs transition hover:bg-[#C97514] disabled:opacity-60"
        >
          {loading ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : speaking ? (
            <Pause className="h-4 w-4 fill-current" />
          ) : (
            <Play className="ml-0.5 h-4 w-4 fill-current" />
          )}
        </button>

        {/* Waveform Bars */}
        <div className="flex items-center gap-1">
          {[14, 22, 18, 26, 20, 14, 24, 18, 12].map((h, i) => (
            <span
              key={i}
              style={{ height: `${h}px` }}
              className={`w-1 rounded-full transition-all ${
                speaking ? 'bg-[#DF861D]' : 'bg-[#DF861D]/45'
              }`}
            />
          ))}
        </div>
      </div>

      <p className="mt-3 text-xs text-[#6F5A4B]">
        {speaking
          ? 'Reading recipe aloud. Tap pause anytime.'
          : 'Tap play to listen hands-free while you cook.'}
      </p>

      {activeAudioUrl && (
        <audio
          controls
          autoPlay
          src={activeAudioUrl}
          onEnded={() => setSpeaking(false)}
          className="mt-3 w-full"
        />
      )}

      {error && (
        <p className="mt-2 rounded-xl bg-rose-50 px-3 py-1.5 text-xs text-rose-800">
          {error}
        </p>
      )}
    </div>
  )
}
