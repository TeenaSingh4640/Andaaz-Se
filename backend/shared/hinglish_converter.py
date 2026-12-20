"""Universal Indic-script & multilingual-to-Hinglish phonetic converter and bilingual helper."""

from __future__ import annotations

import re

# Standard Brahmi-derived Unicode block start offsets (each block spans 128 codepoints)
INDIC_BLOCKS: list[tuple[int, str]] = [
    (0x0900, "hi"),  # Devanagari (Hindi / Marathi)
    (0x0980, "bn"),  # Bengali / Assamese
    (0x0A00, "pa"),  # Gurmukhi (Punjabi)
    (0x0A80, "gu"),  # Gujarati
    (0x0B00, "or"),  # Odia
    (0x0B80, "ta"),  # Tamil
    (0x0C00, "te"),  # Telugu
    (0x0C80, "kn"),  # Kannada
    (0x0D00, "ml"),  # Malayalam
]

LANGUAGE_DISPLAY_NAMES: dict[str, str] = {
    "hi": "Hindi",
    "ur": "Urdu",
    "bn": "Bengali",
    "kn": "Kannada",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ml": "Malayalam",
    "or": "Odia",
    "en": "English",
    "auto": "Multilingual",
}

_INDEP_VOWELS: dict[int, str] = {
    0x05: "a",
    0x06: "aa",
    0x07: "i",
    0x08: "ee",
    0x09: "u",
    0x0A: "oo",
    0x0B: "ri",
    0x0E: "e",
    0x0F: "e",
    0x10: "ai",
    0x12: "o",
    0x13: "o",
    0x14: "au",
}

_CONSONANTS: dict[int, str] = {
    0x15: "k",
    0x16: "kh",
    0x17: "g",
    0x18: "gh",
    0x19: "ng",
    0x1A: "ch",
    0x1B: "chh",
    0x1C: "j",
    0x1D: "jh",
    0x1E: "ny",
    0x1F: "t",
    0x20: "th",
    0x21: "d",
    0x22: "dh",
    0x23: "n",
    0x24: "t",
    0x25: "th",
    0x26: "d",
    0x27: "dh",
    0x28: "n",
    0x29: "n",
    0x2A: "p",
    0x2B: "ph",
    0x2C: "b",
    0x2D: "bh",
    0x2E: "m",
    0x2F: "y",
    0x30: "r",
    0x31: "r",
    0x32: "l",
    0x33: "l",
    0x34: "l",
    0x35: "v",
    0x36: "sh",
    0x37: "sh",
    0x38: "s",
    0x39: "h",
    # Nukta / extra consonants (e.g. Hindi ड़/ढ़, Bengali ড়/ঢ়/য়, Gurmukhi ਖ਼)
    0x58: "q",
    0x59: "kh",
    0x5A: "gh",
    0x5B: "z",
    0x5C: "r",
    0x5D: "rh",
    0x5E: "f",
    0x5F: "y",
}

_MATRAS: dict[int, str] = {
    0x3E: "a",
    0x3F: "i",
    0x40: "i",
    0x41: "u",
    0x42: "oo",
    0x43: "ri",
    0x46: "e",
    0x47: "e",
    0x48: "ai",
    0x4A: "o",
    0x4B: "o",
    0x4C: "au",
}

_NASAL_AND_SPECIAL: dict[int, str] = {
    0x01: "n",  # Chandrabindu
    0x02: "n",  # Anusvara
    0x03: "h",  # Visarga
    0x3C: "",   # Nukta
    0x64: ".",  # Danda
    0x65: ".",  # Double danda
}

# Frequent regional Indian cooking words (Kannada, Bengali, Tamil, Telugu, Gujarati, Hindi)
# mapped cleanly to conversational Romanized Hinglish + English equivalents when translating raw ASR.
_REGIONAL_TO_HINGLISH_CULINARY: dict[str, tuple[str, str]] = {
    # Salt
    "uppu": ("namak", "salt"),
    "upp": ("namak", "salt"),
    "nun": ("namak", "salt"),
    "noon": ("namak", "salt"),
    "lun": ("namak", "salt"),
    "mithu": ("namak", "salt"),
    # Oil / Ghee / Butter
    "enne": ("tel", "cooking oil"),
    "enn": ("tel", "cooking oil"),
    "ennai": ("tel", "cooking oil"),
    "nune": ("tel", "cooking oil"),
    "tel": ("tel", "cooking oil"),
    "tuppa": ("ghee", "clarified butter"),
    "ghi": ("ghee", "clarified butter"),
    "nei": ("ghee", "clarified butter"),
    "neyyi": ("ghee", "clarified butter"),
    "benne": ("makkhan", "butter"),
    "makhon": ("makkhan", "butter"),
    # Water & Dairy
    "neeru": ("paani", "water"),
    "neer": ("paani", "water"),
    "jol": ("paani", "water"),
    "thanni": ("paani", "water"),
    "haalu": ("doodh", "milk"),
    "dudh": ("doodh", "milk"),
    "paal": ("doodh", "milk"),
    "mosaru": ("dahi", "yogurt / curd"),
    "doi": ("dahi", "yogurt / curd"),
    "thayir": ("dahi", "yogurt / curd"),
    # Sweeteners & Spices
    "sakkare": ("cheeni", "sugar"),
    "chini": ("cheeni", "sugar"),
    "chakkara": ("cheeni", "sugar"),
    "bella": ("gud", "jaggery"),
    "gur": ("gud", "jaggery"),
    "arishina": ("haldi", "turmeric"),
    "arisin": ("haldi", "turmeric"),
    "holud": ("haldi", "turmeric"),
    "halud": ("haldi", "turmeric"),
    "manjal": ("haldi", "turmeric"),
    "pasupu": ("haldi", "turmeric"),
    "menasinakai": ("mirch", "chilli"),
    "menasu": ("kali mirch", "black pepper"),
    "lonka": ("mirch", "chilli"),
    "lanka": ("mirch", "chilli"),
    "jeerige": ("jeera", "cumin seeds"),
    "jire": ("jeera", "cumin seeds"),
    "sasive": ("rai", "mustard seeds"),
    "shorshe": ("sarson", "mustard seeds"),
    "kadugu": ("rai", "mustard seeds"),
    "ing": ("hing", "asafoetida"),
    "ingu": ("hing", "asafoetida"),
    # Aromatics & Veggies
    "eerulli": ("pyaaz", "onions"),
    "irulli": ("pyaaz", "onions"),
    "peyaj": ("pyaaz", "onions"),
    "vengayam": ("pyaaz", "onions"),
    "bellulli": ("lahsun", "garlic"),
    "roshun": ("lahsun", "garlic"),
    "poondu": ("lahsun", "garlic"),
    "shunti": ("adrak", "ginger"),
    "shonti": ("adrak", "ginger"),
    "ada": ("adrak", "ginger"),
    "inji": ("adrak", "ginger"),
    "allam": ("adrak", "ginger"),
    "huli": ("imli", "tamarind"),
    "tetul": ("imli", "tamarind"),
    "karibevu": ("kadi patta", "curry leaves"),
    "kotthambari": ("dhania", "coriander"),
    "dhonepata": ("dhania patta", "coriander leaves"),
    "akki": ("chawal", "rice"),
    "bhat": ("chawal", "rice"),
    "chaal": ("chawal", "rice"),
    "bele": ("dal", "lentils"),
    # Cooking actions & measures
    "haki": ("dalo", "add"),
    "hakiri": ("dalo", "add"),
    "haakiri": ("dalo", "add"),
    "dina": ("dalo", "add"),
    "din": ("dalo", "add"),
    "dao": ("dalo", "add"),
    "daao": ("dalo", "add"),
    "kalasi": ("milao", "mix"),
    "kalisiri": ("milao", "mix"),
    "meshao": ("milao", "mix"),
    "bhajo": ("bhuno", "roast / fry"),
    "huriyiri": ("bhuno", "roast / fry"),
    "huri": ("bhuno", "roast / fry"),
    "chutki": ("chutki", "pinch"),
    "swad": ("swad", "taste"),
    "svalp": ("thoda sa", "a little bit"),
    "svalpa": ("thoda sa", "a little bit"),
    "swalpa": ("thoda sa", "a little bit"),
    "solpa": ("thoda sa", "a little bit"),
    "ektu": ("thoda sa", "a little bit"),
    "ekatu": ("thoda sa", "a little bit"),
    "thodaa": ("thoda", "a little bit"),
    "konjam": ("thoda sa", "a little bit"),
    "chamacha": ("chamach", "spoon"),
    "chamoch": ("chamach", "spoon"),
    "ondu": ("ek", "one"),
    "ekta": ("ek", "one"),
    "bisi": ("garam", "hot"),
    "gorom": ("garam", "hot"),
}


def _is_urdu_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x0600 <= cp <= 0x06FF)
        or (0x0750 <= cp <= 0x077F)
        or (0xFB50 <= cp <= 0xFDFF)
        or (0xFE70 <= cp <= 0xFEFF)
    )


_URDU_CULINARY_WORDS: dict[str, tuple[str, str]] = {
    "تھوڑا": ("thoda", "a little"),
    "سا": ("sa", "bit"),
    "ایک": ("ek", "one"),
    "مٹھی": ("mutthi", "handful"),
    "چٹکی": ("chutki", "pinch"),
    "بھر": ("bhar", "full"),
    "چمچ": ("chamach", "spoon"),
    "کٹوری": ("katori", "small bowl"),
    "کڑاہی": ("kadhai", "wok / pan"),
    "توا": ("tawa", "griddle"),
    "پیاز": ("pyaaz", "onions"),
    "نمک": ("namak", "salt"),
    "تیل": ("tel", "cooking oil"),
    "گھی": ("ghee", "clarified butter"),
    "ہلدی": ("haldi", "turmeric"),
    "مرچ": ("mirch", "chilli"),
    "لہسن": ("lahsun", "garlic"),
    "ادرک": ("adrak", "ginger"),
    "دھنیا": ("dhania", "coriander"),
    "زیرہ": ("jeera", "cumin"),
    "چینی": ("cheeni", "sugar"),
    "دودھ": ("doodh", "milk"),
    "پانی": ("paani", "water"),
    "ٹماٹر": ("tamatar", "tomatoes"),
    "آلو": ("aloo", "potatoes"),
    "گوشت": ("gosht", "meat"),
    "چاول": ("chawal", "rice"),
    "دال": ("dal", "lentils"),
    "پکاؤ": ("pakao", "cook"),
    "پکائیں": ("pakayein", "cook"),
    "ڈالو": ("dalo", "add"),
    "ڈالیں": ("dalein", "add"),
    "ملاؤ": ("milao", "mix"),
    "ملائیں": ("milayein", "mix"),
    "بھونو": ("bhuno", "roast / saute"),
    "بھونیں": ("bhunein", "roast / saute"),
    "گرم": ("garam", "hot / warm"),
    "کریں": ("karein", "do"),
    "کرو": ("karo", "do"),
    "اور": ("aur", "and"),
    "میں": ("mein", "in"),
    "پر": ("par", "on"),
    "تک": ("tak", "until"),
    "جب": ("jab", "when"),
    "سنہرا": ("sunehra", "golden"),
    "خوشبو": ("khushboo", "aroma"),
}

_URDU_CHAR_MAP: dict[str, str] = {
    "ا": "a", "آ": "aa", "أ": "a", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ث": "s",
    "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d", "ڈ": "d", "ذ": "z", "ر": "r",
    "ڑ": "r", "ز": "z", "ژ": "zh", "س": "s", "ش": "sh", "ص": "s", "ض": "z", "ط": "t",
    "ظ": "z", "ع": "a", "غ": "gh", "ف": "f", "ق": "q", "ک": "k", "گ": "g", "ل": "l",
    "م": "m", "ن": "n", "ں": "n", "و": "o", "ہ": "h", "ھ": "h", "ء": "", "ی": "i",
    "ے": "e", "ئ": "i", "ؤ": "o", "ِ": "i", "َ": "a", "ُ": "u", "ْ": "", "ّ": "",
}


def urdu_word_to_latin(word: str) -> str:
    """Phonetic transliteration of Urdu/Perso-Arabic word into Romanized Hinglish."""
    cleaned = word.strip(".,!?;:\"'۔،؟")
    if cleaned in _URDU_CULINARY_WORDS:
        return _URDU_CULINARY_WORDS[cleaned][0]
    out: list[str] = []
    for ch in word:
        if ch in _URDU_CHAR_MAP:
            out.append(_URDU_CHAR_MAP[ch])
        else:
            out.append(ch)
    return "".join(out)


def _find_indic_block(ch: str) -> tuple[int, str] | None:
    cp = ord(ch)
    for base, lang in INDIC_BLOCKS:
        if base <= cp < base + 0x80:
            return base, lang
    return None


def detect_script_language(text: str) -> str:
    """Detect the dominant script language code ('ur', 'kn', 'bn', 'hi', 'ta', ..., or 'en')."""
    counts: dict[str, int] = {}
    for ch in text:
        if _is_urdu_char(ch):
            counts["ur"] = counts.get("ur", 0) + 1
            continue
        hit = _find_indic_block(ch)
        if hit is not None:
            _, lang = hit
            counts[lang] = counts.get(lang, 0) + 1
    if not counts:
        return "en"
    return max(counts.items(), key=lambda kv: kv[1])[0]


def indic_word_to_latin(word: str) -> str:
    """Phonetic transliteration of any Brahmi-derived Unicode word into readable Latin/Hinglish."""
    out: list[str] = []
    n = len(word)
    i = 0
    while i < n:
        ch = word[i]
        hit = _find_indic_block(ch)
        if hit is None:
            out.append(ch)
            i += 1
            continue

        base, lang = hit
        off = ord(ch) - base

        if 0x66 <= off <= 0x6F:
            out.append(str(off - 0x66))
            i += 1
            continue

        if off in _INDEP_VOWELS:
            out.append(_INDEP_VOWELS[off])
            i += 1
            continue

        if off in _NASAL_AND_SPECIAL:
            out.append(_NASAL_AND_SPECIAL[off])
            i += 1
            continue

        if off in _CONSONANTS:
            cons = _CONSONANTS[off]
            # Look ahead cleanly for nukta (0x3C), virama (0x4D), or vowel matra (0x3E..0x4C)
            j = i + 1
            if j < n:
                nh = _find_indic_block(word[j])
                if nh and (ord(word[j]) - nh[0]) == 0x3C:  # nukta modifier
                    j += 1
            out.append(cons)

            has_explicit_vowel_or_virama = False
            if j < n:
                nh = _find_indic_block(word[j])
                if nh:
                    noff = ord(word[j]) - nh[0]
                    if noff == 0x4D:  # Virama suppresses inherent 'a'
                        has_explicit_vowel_or_virama = True
                        i = j + 1
                    elif noff in _MATRAS:
                        out.append(_MATRAS[noff])
                        has_explicit_vowel_or_virama = True
                        i = j + 1
                    elif noff in {0x4E, 0x55, 0x56, 0x57}:  # script-specific length mark
                        i = j + 1
                    else:
                        i = j
                else:
                    i = j
            else:
                i = j

            if not has_explicit_vowel_or_virama:
                # Apply standard schwa retention on internal syllables, schwa deletion at word-end
                # (South Indian scripts keep final vowels more softly except casual loan endings,
                #  while North/East Indian scripts drop final schwa unless virama/vowel follows)
                is_last = i >= n or not _find_indic_block(word[i])
                if not is_last or lang in {"kn", "te", "ml"}:
                    if not is_last:
                        out.append("a")
            continue

        # Vowel matra orphaned or unhandled modifier
        if off in _MATRAS:
            out.append(_MATRAS[off])
        i += 1

    res = "".join(out)
    # Clean common readable Hinglish digraph smoothing (e.g. Bengali/Kannada 'b'+'h' -> bh already handled)
    return re.sub(r"([aeiou])\1{2,}", r"\1\1", res)


def normalize_token_to_hinglish(token: str) -> tuple[str, str | None]:
    """Convert any token (Urdu, Kannada, Bengali, Devanagari, Tamil, etc.) to Romanized Hinglish + English hint."""
    cleaned = token.strip(".,!?;:\"'।۔،؟")
    if not cleaned:
        return "", None

    if cleaned in _URDU_CULINARY_WORDS:
        return _URDU_CULINARY_WORDS[cleaned]

    detected = detect_script_language(cleaned)
    if detected == "ur":
        roman = urdu_word_to_latin(cleaned)
    elif detected != "en":
        roman = indic_word_to_latin(cleaned)
    else:
        roman = cleaned

    low = roman.lower()
    if low in _REGIONAL_TO_HINGLISH_CULINARY:
        hinglish_word, eng = _REGIONAL_TO_HINGLISH_CULINARY[low]
        return hinglish_word, eng

    # Check common suffix stripping (e.g. Bengali '-er'/'-ta', Kannada '-annu'/'-galu', Hindi '-on')
    for suf in ("annu", "galu", "er", "ta", "ke"):
        if len(low) > len(suf) + 2 and low.endswith(suf):
            stem = low[: -len(suf)]
            if stem in _REGIONAL_TO_HINGLISH_CULINARY:
                hinglish_word, eng = _REGIONAL_TO_HINGLISH_CULINARY[stem]
                return hinglish_word, eng

    return roman, None


def convert_text_to_bilingual(
    text: str,
    source_lang: str | None = None,
) -> dict[str, str]:
    """Return Romanized Hinglish version, best English translation hint, and detected language."""
    if not text or not text.strip():
        return {"source_language": source_lang or "auto", "hinglish": "", "english_hint": ""}

    detected = source_lang if (source_lang and source_lang != "auto") else detect_script_language(text)
    tokens = re.findall(r"\S+", text)
    hinglish_tokens: list[str] = []
    eng_tokens: list[str] = []

    for tok in tokens:
        h_tok, e_hint = normalize_token_to_hinglish(tok)
        if h_tok:
            hinglish_tokens.append(h_tok)
        eng_tokens.append(e_hint or h_tok or tok)

    hinglish_str = " ".join(hinglish_tokens)
    english_str = " ".join(eng_tokens) if detected != "en" else text
    return {
        "source_language": detected,
        "hinglish": hinglish_str,
        "english_hint": english_str,
    }
