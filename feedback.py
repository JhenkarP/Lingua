import os
import torch
from transformers import pipeline
import requests
from langdetect import detect

# You insisted on hard-coding. Replace with a new key ASAP.
GEMINI_API_KEY = "AIzaSyCPhUfGNeUQVUBrvxr4YDzZD7pfR6kMiAw"

LANGUAGES = {
    "Hindi": "hin_Deva",
    "Bengali": "ben_Beng",
    "Marathi": "mar_Deva",
    "Telugu": "tel_Telu",
    "Tamil": "tam_Taml",
    "Gujarati": "guj_Gujr",
    "Kannada": "kan_Knda",
    "Malayalam": "mal_Mlym",
    "Punjabi": "pan_Guru",
    "Odia": "ory_Orya",
    "Urdu": "urd_Arab",
    "Assamese": "asm_Beng",
    "Bodo": "brx_Deva",
    "Dogri": "doi_Deva",
    "Konkani": "kok_Deva",
    "Maithili": "mai_Deva",
    "Manipuri (Meitei)": "mni_Beng",
    "Sanskrit": "san_Deva",
    "Santali": "sat_Olck",
    "Sindhi": "snd_Arab",
    "Kashmiri": "kas_Arab",
    "Nepali": "npi_Deva",
    "English": "eng_Latn",
    "French": "fra_Latn",
    "Spanish": "spa_Latn",
    "German": "deu_Latn",
    "Portuguese": "por_Latn",
    "Chinese (Simplified)": "zho_Hans",
    "Japanese": "jpn_Jpan",
    "Korean": "kor_Hang",
    "Arabic": "ara_Arab",
    "Tulu": "tcy_Knda",
}

TTS_LANG_MAP = {
    "eng_Latn": "en", "fra_Latn": "fr", "spa_Latn": "es", "deu_Latn": "de",
    "por_Latn": "pt", "zho_Hans": "zh-CN", "jpn_Jpan": "ja", "kor_Hang": "ko",
    "ara_Arab": "ar", "hin_Deva": "hi", "ben_Beng": "bn", "pan_Guru": "pa",
    "guj_Gujr": "gu", "mar_Deva": "mr", "tam_Taml": "ta", "tel_Telu": "te",
    "kan_Knda": "kn", "mal_Mlym": "ml", "urd_Arab": "ur", "npi_Deva": "ne",
}

STYLES_E2 = [
    "joy", "sadness", "anger", "fear", "disgust",
    "sarcastic", "polite", "formal", "casual", "motivational",
]

_TRANSLATOR_CACHE = {}

_LANGDETECT_TO_NLLB = {
    "en": "eng_Latn", "hi": "hin_Deva", "bn": "ben_Beng", "mr": "mar_Deva",
    "te": "tel_Telu", "ta": "tam_Taml", "gu": "guj_Gujr", "kn": "kan_Knda",
    "ml": "mal_Mlym", "pa": "pan_Guru", "or": "ory_Orya", "as": "asm_Beng",
    "ne": "npi_Deva", "ur": "urd_Arab", "fr": "fra_Latn", "es": "spa_Latn",
    "de": "deu_Latn", "pt": "por_Latn", "zh-cn": "zho_Hans", "ja": "jpn_Jpan",
    "ko": "kor_Hang", "ar": "ara_Arab",
}

def detect_nllb_lang(text: str) -> str:
    try:
        code = detect(text).lower()
    except Exception:
        return "eng_Latn"
    return _LANGDETECT_TO_NLLB.get(code, "eng_Latn")


# Emotion model
if torch.cuda.is_available():
    emotion_model = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        device=0,
    )
else:
    emotion_model = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        device=-1,
    )


def get_translator(src_lang: str, tgt_lang: str):
    key = (src_lang, tgt_lang)
    if key in _TRANSLATOR_CACHE:
        return _TRANSLATOR_CACHE[key]

    translator = pipeline(
        "translation",
        model="facebook/nllb-200-distilled-600M",
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        device=0 if torch.cuda.is_available() else -1,
        torch_dtype=torch.float16 if torch.cuda.is_available() else None,
    )

    _TRANSLATOR_CACHE[key] = translator
    return translator


def translate_nllb(text: str, src_lang: str, tgt_lang: str) -> str:
    try:
        out = get_translator(src_lang, tgt_lang)(text, max_length=400)
        return out[0]["translation_text"]
    except Exception:
        return text


# 🔥 FIXED GEMINI ENDPOINT (NO MORE 404)
def gemini_send_prompt(prompt: str) -> str:
    if not GEMINI_API_KEY:
        return "[Gemini API key missing]"

    url = (
        "https://generativelanguage.googleapis.com/v1/models/"
    "gemini-2.5-flash:generateContent"
        f"?key={GEMINI_API_KEY}"
    )

    payload = { "contents": [ { "parts": [ { "text": prompt } ] } ] }

    try:
        r = requests.post(url, json=payload, timeout=30)
        r.raise_for_status()
        data = r.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        return f"[Gemini error: {e}]"


def detect_emotion(text: str, src_lang: str):
    try:
        emo_input = text if src_lang == "eng_Latn" else translate_nllb(text, src_lang, "eng_Latn")
        r = emotion_model(emo_input)[0]
        return {"label": r["label"].lower(), "score": float(r["score"])}
    except Exception:
        return None


def translate_with_style(src_lang: str, tgt_lang: str, text: str, style: str) -> str:
    literal = translate_nllb(text, src_lang, tgt_lang)
    prompt = (
        f"Rewrite the text in target language code {tgt_lang}."
        f" Tone: {style}.\n\nOriginal:\n{text}\n\nLiteral:\n{literal}\n\n"
        "Return only the rewritten output, nothing else."
    )
    return gemini_send_prompt(prompt)


def cultural_feedback(src_lang: str, text: str) -> str:
    name = next((n for n, c in LANGUAGES.items() if c == src_lang), src_lang)
    prompt = (
        f"Linguistic & cultural insight for {name} ({src_lang}):\n"
        f"\"{text}\"\n\n"
        "Explain in 3–4 short English sentences including one fun fact."
    )
    return gemini_send_prompt(prompt)
