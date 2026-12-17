import { useState } from 'react'
import { Loader2, Square, Volume2 } from 'lucide-react'
import { requestRecipeAudio, type AuthSession } from '../api'

interface Props {
  session: AuthSession
  recipeId: string
  isDemo: boolean
}

export function PollyPlayer({ session, recipeId, isDemo }: Props) {
  const [loadingLang, setLoadingLang] = useState<'en' | 'hi' | null>(null)
  const [activeAudioUrl, setActiveAudioUrl] = useState<string | null>(null)
  const [script, setScript] = useState<string | null>(null)
  const [voiceLabel, setVoiceLabel] = useState<string | null>(null)
  const [speaking, setSpeaking] = useState(false)
  const [error, setError] = useState<string | null>(null)

  function stopPlayback() {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel()
    }
    setActiveAudioUrl(null)
    setSpeaking(false)
  }

  async function handleListen(lang: 'en' | 'hi') {
    stopPlayback()
    setLoadingLang(lang)
    setError(null)
    try {
      const res = await requestRecipeAudio(session, recipeId, lang, isDemo)
      setScript(res.script)
      setVoiceLabel(res.voice)
      if (res.mode === 'polly_s3' && res.audio_url) {
        setActiveAudioUrl(res.audio_url)
        setSpeaking(true)
      } else if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        const utter = new SpeechSynthesisUtterance(res.script)
        utter.lang = lang === 'hi' ? 'hi-IN' : 'en-IN'
        utter.rate = 0.96
        utter.onend = () => setSpeaking(false)
        setSpeaking(true)
        window.speechSynthesis.speak(utter)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to generate audio')
    } finally {
      setLoadingLang(null)
    }
  }

  return (
    <div className="rounded-2xl border border-[#E5C9A8] bg-[#FFFDF8] p-4 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <Volume2 className="h-5 w-5 text-[#9E3B1F]" />
          <div>
            <p className="text-sm font-bold text-[#2D211B]">
              Listen to Dadi&apos;s Recipe (Amazon Polly EN / HI)
            </p>
            <p className="text-xs text-[#6B5447]">
              {voiceLabel
                ? `Voice: ${voiceLabel}`
                : 'Hands-free cook-along narration in Hinglish/English or Hindi'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={loadingLang !== null}
            onClick={() => void handleListen('en')}
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#9E3B1F] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#822F17] disabled:opacity-60"
          >
            {loadingLang === 'en' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            Listen (English)
          </button>
          <button
            type="button"
            disabled={loadingLang !== null}
            onClick={() => void handleListen('hi')}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[#D8BE9F] bg-white px-3.5 py-2 text-xs font-semibold text-[#5B4538] hover:bg-[#FBF6EE] disabled:opacity-60"
          >
            {loadingLang === 'hi' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            Listen (Hindi)
          </button>
          {speaking && (
            <button
              type="button"
              onClick={stopPlayback}
              className="inline-flex items-center gap-1 rounded-xl bg-stone-200 px-3 py-2 text-xs font-semibold text-stone-800"
            >
              <Square className="h-3 w-3" />
              Stop
            </button>
          )}
        </div>
      </div>

      {activeAudioUrl && (
        <audio controls autoPlay src={activeAudioUrl} className="mt-3 w-full" />
      )}
      {error && <p className="mt-2 text-xs text-red-700">{error}</p>}
      {script && (
        <p className="mt-3 rounded-xl bg-[#FBF6EE] p-3 text-xs leading-relaxed text-[#5B4538]">
          {script}
        </p>
      )}
    </div>
  )
}
