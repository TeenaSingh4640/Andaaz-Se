import { useState } from 'react'
import { Loader2, Square, Volume2 } from 'lucide-react'
import { requestRecipeAudio, type AuthSession } from '../api'

interface Props {
  session: AuthSession
  recipeId: string
  isDemo: boolean
}

export function PollyPlayer({ session, recipeId, isDemo }: Props) {
  const [loadingLang, setLoadingLang] = useState<'hinglish' | 'english' | null>(null)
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

  async function handleListen(lang: 'hinglish' | 'english') {
    stopPlayback()
    setLoadingLang(lang)
    setError(null)
    try {
      const res = await requestRecipeAudio(session, recipeId, lang, isDemo, { scope: 'full' })
      setScript(res.script)
      setVoiceLabel(res.voice)
      if (res.audio_url && res.mode !== 'browser_tts') {
        setActiveAudioUrl(res.audio_url)
        setSpeaking(true)
      } else if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        const utter = new SpeechSynthesisUtterance(res.script)
        utter.lang = lang === 'hinglish' ? 'hi-IN' : 'en-IN'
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
    <div className="mt-4 rounded-xl border border-[#EFE6DA] bg-[#FAF6F0] px-3.5 py-2.5 print:hidden">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-7 w-7 items-center justify-center rounded-full bg-[#A83B1E] text-white">
            <Volume2 className="h-3.5 w-3.5" />
          </div>
          <div className="text-xs">
            <span className="font-bold text-[#231915]">Read Full Recipe (Amazon Polly)</span>
            <span className="ml-2 text-[#6D594D]">
              {voiceLabel ? `· Voice: ${voiceLabel}` : '· Kajal Bilingual Hinglish / EN'}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            disabled={loadingLang !== null}
            onClick={() => void handleListen('hinglish')}
            className="inline-flex items-center gap-1 rounded-lg border border-[#E2D5C5] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#231915] hover:border-[#A83B1E]/40 hover:text-[#A83B1E] disabled:opacity-60"
          >
            {loadingLang === 'hinglish' && <Loader2 className="h-3 w-3 animate-spin" />}
            Hinglish
          </button>
          <button
            type="button"
            disabled={loadingLang !== null}
            onClick={() => void handleListen('english')}
            className="inline-flex items-center gap-1 rounded-lg border border-[#E2D5C5] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#231915] hover:border-[#A83B1E]/40 hover:text-[#A83B1E] disabled:opacity-60"
          >
            {loadingLang === 'english' && <Loader2 className="h-3 w-3 animate-spin" />}
            English
          </button>
          {speaking && (
            <button
              type="button"
              onClick={stopPlayback}
              className="inline-flex items-center gap-1 rounded-lg bg-[#231915] px-2.5 py-1 text-[11px] font-semibold text-white"
            >
              <Square className="h-2.5 w-2.5 fill-current" />
              Stop
            </button>
          )}
        </div>
      </div>

      {activeAudioUrl && (
        <audio
          controls
          autoPlay
          src={activeAudioUrl}
          onEnded={() => setSpeaking(false)}
          className="mt-2.5 h-8 w-full"
        />
      )}
      {error && <p className="mt-1.5 text-[11px] text-rose-700">{error}</p>}
      {script && speaking && (
        <p className="mt-1.5 line-clamp-2 text-[11px] italic text-[#6D594D]">“{script}”</p>
      )}
    </div>
  )
}
