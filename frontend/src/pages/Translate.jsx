// Anveshana/frontend/src/pages/Translate.jsx
import React, { useState, useRef, useEffect, useMemo } from "react";
import { HiArrowsRightLeft } from "react-icons/hi2";
import api from "../api/axiosinstance";
import { FaPlay } from "react-icons/fa";

const LANGUAGE_MAP = {
  Hindi: "hin_Deva",
  Bengali: "ben_Beng",
  Marathi: "mar_Deva",
  Telugu: "tel_Telu",
  Tamil: "tam_Taml",
  Gujarati: "guj_Gujr",
  Kannada: "kan_Knda",
  Malayalam: "mal_Mlym",
  Punjabi: "pan_Guru",
  Odia: "ory_Orya",
  Urdu: "urd_Arab",
  Assamese: "asm_Beng",
  Bodo: "brx_Deva",
  Dogri: "doi_Deva",
  Konkani: "kok_Deva",
  Maithili: "mai_Deva",
  "Manipuri (Meitei)": "mni_Beng",
  Sanskrit: "san_Deva",
  Santali: "sat_Olck",
  Sindhi: "snd_Arab",
  Kashmiri: "kas_Arab",
  Nepali: "npi_Deva",
  English: "eng_Latn",
  French: "fra_Latn",
  Spanish: "spa_Latn",
  German: "deu_Latn",
  Portuguese: "por_Latn",
  "Chinese (Simplified)": "zho_Hans",
  Japanese: "jpn_Jpan",
  Korean: "kor_Hang",
  Arabic: "ara_Arab",
  Tulu: "tcy_Knda",
};

const TTS_SUPPORTED = [
  "eng_Latn",
  "fra_Latn",
  "spa_Latn",
  "deu_Latn",
  "por_Latn",
  "zho_Hans",
  "jpn_Jpan",
  "kor_Hang",
  "ara_Arab",
  "hin_Deva",
  "ben_Beng",
  "pan_Guru",
  "guj_Gujr",
  "mar_Deva",
  "tam_Taml",
  "tel_Telu",
  "kan_Knda",
  "mal_Mlym",
  "urd_Arab",
  "npi_Deva",
];

const EMOJI = {
  anger: "😡",
  fear: "😨",
  disgust: "🤢",
  sadness: "😢",
  joy: "😊",
  neutral: "😐",
};

const STYLES = [
  "joy",
  "sadness",
  "anger",
  "fear",
  "disgust",
  "sarcastic",
  "polite",
  "formal",
  "casual",
  "motivational",
];

function GridDropdown({ value, onChange, languages, label }) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const containerRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    function handleClick(e) {
      if (containerRef.current && !containerRef.current.contains(e.target)) {
        setOpen(false);
      }
    }
    document.addEventListener("mousedown", handleClick);
    return () => document.removeEventListener("mousedown", handleClick);
  }, []);

  useEffect(() => {
    if (open && inputRef.current) inputRef.current.focus();
    if (!open) setQuery("");
  }, [open]);

  const filtered = useMemo(() => {
    const q = query.toLowerCase().trim();
    if (!q) return languages;
    return languages.filter((lang) => lang.toLowerCase().includes(q));
  }, [query, languages]);

  return (
    <div className="relative w-full" ref={containerRef}>
      <label className="text-gray-300 mb-1 block">{label}</label>

      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="w-full text-left bg-[#0d1b2a] text-white px-4 py-3 rounded-lg flex items-center justify-between border border-[#1b263b] hover:border-blue-500 transition"
      >
        <span className="truncate">{value}</span>
        <span className="opacity-80">{open ? "▲" : "▼"}</span>
      </button>

      {open && (
        <div
          className="absolute left-0 mt-2 bg-[#0b1320] border border-[#1b263b] text-white rounded-xl shadow-2xl z-50 p-4 max-h-96 overflow-hidden"
          style={{ width: "130%", minWidth: "340px" }}
        >
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search language..."
            className="w-full bg-[#0d1b2a] border border-[#1b263b] text-white px-3 py-2 rounded-lg mb-4"
          />

          <div className="overflow-y-auto max-h-72 pr-2">
            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
              {filtered.map((lang) => (
                <button
                  key={lang}
                  onClick={() => {
                    onChange(lang);
                    setOpen(false);
                  }}
                  className={`w-full px-4 py-3 rounded-lg text-left border ${
                    lang === value
                      ? "bg-[#1b263b] border-blue-500 shadow-[0_0_15px_rgba(0,120,255,0.3)] font-medium"
                      : "bg-[#162238] border-[#1b263b] hover:bg-[#1e2f48]"
                  }`}
                >
                  {lang}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function Translate() {
  const [fromLang, setFromLang] = useState("English");
  const [toLang, setToLang] = useState("Spanish");
  const [inputText, setInputText] = useState("");
  const [translatedText, setTranslatedText] = useState("");
  const [audioPath, setAudioPath] = useState("");
  const [loadingTranslate, setLoadingTranslate] = useState(false);
  const [loadingAudio, setLoadingAudio] = useState(false);
  const [emotion, setEmotion] = useState("");
  const [emotionScore, setEmotionScore] = useState(null);

  const [style, setStyle] = useState("");
  const [rewrittenText, setRewrittenText] = useState("");
  const [loadingRewrite, setLoadingRewrite] = useState(false);

  const [feedback, setFeedback] = useState("");
  const [loadingFeedback, setLoadingFeedback] = useState(false);

  const languages = Object.keys(LANGUAGE_MAP).sort();

  const swapLanguages = () => {
    const prevFrom = fromLang;
    const prevTo = toLang;
    const prevInput = inputText;
    const prevOutput = translatedText;

    setFromLang(prevTo);
    setToLang(prevFrom);
    setInputText(prevOutput);
    setTranslatedText(prevInput);
    setAudioPath("");
    setEmotion("");
    setEmotionScore(null);
    setRewrittenText("");
    setFeedback("");
  };

  async function PostAxios() {
    if (!inputText.trim()) return;
    setLoadingTranslate(true);
    setRewrittenText("");
    setFeedback("");

    const body = {
      text: inputText,
      src_lang: LANGUAGE_MAP[fromLang],
      tgt_lang: LANGUAGE_MAP[toLang],
      model_size: "small",
      voice_output: true,
    };

    try {
      const res = await api.post("/translate-text", body);
      setTranslatedText(res.data.translated_text || "");
      setAudioPath(res.data.audio_file || "");
      setEmotion(res.data.emotion || "");
      setEmotionScore(res.data.emotion_score || null);
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingTranslate(false);
    }
  }

  function PlayAudio() {
    if (!audioPath) return;
    setLoadingAudio(true);
    const fullUrl = "http://localhost:8000" + audioPath;
    const audio = new Audio(fullUrl);

    audio.oncanplaythrough = () => {
      audio.play();
      setLoadingAudio(false);
    };

    audio.onerror = () => {
      setLoadingAudio(false);
    };
  }

  async function handleRewrite() {
    if (!inputText.trim() || !translatedText.trim() || !style) return;
    setLoadingRewrite(true);
    setRewrittenText("");

    try {
      const res = await api.post("/rewrite-style", {
        text: inputText, // original sentence
        src_lang: LANGUAGE_MAP[fromLang],
        tgt_lang: LANGUAGE_MAP[toLang],
        style,
      });
      setRewrittenText(res.data.rewritten || "");
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingRewrite(false);
    }
  }

  async function handleFeedback() {
    if (!inputText.trim()) return;
    setLoadingFeedback(true);
    setFeedback("");

    try {
      const res = await api.post("/cultural-feedback", {
        text: inputText,
        src_lang: LANGUAGE_MAP[fromLang],
      });
      setFeedback(res.data.feedback || "");
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingFeedback(false);
    }
  }

  return (
    <div className="bg-gray-950 min-h-screen flex flex-col items-center px-4 py-10 text-white">
      <div className="text-center mb-10">
        <h1 className="text-3xl font-bold text-blue-400 mb-2">
          LinguaBridge Pro Translator
        </h1>
        <p className="text-gray-400 text-sm">
          Multilingual translation • Emotion insight • Style rewriting • Cultural context
        </p>
      </div>

      <div className="bg-gray-900 w-full max-w-6xl rounded-2xl p-6 shadow-2xl border border-[#1b263b]">
        {/* Language selectors */}
        <div className="flex flex-col md:flex-row items-center justify-between gap-6 mb-6">
          <GridDropdown
            label="From"
            value={fromLang}
            onChange={setFromLang}
            languages={languages}
          />

          <button
            onClick={swapLanguages}
            className="bg-blue-600 p-2 rounded-full hover:bg-blue-500 transition transform hover:rotate-180 duration-300"
          >
            <HiArrowsRightLeft size={22} />
          </button>

          <GridDropdown
            label="To"
            value={toLang}
            onChange={setToLang}
            languages={languages}
          />
        </div>

        {/* Main translation area */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <textarea
            rows="8"
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="Enter text..."
            className="bg-gray-800 text-gray-200 p-4 rounded-xl focus:ring-2 focus:ring-blue-500 outline-none border border-transparent focus:border-blue-500"
          />

          <div className="flex flex-col h-full">
            <textarea
              rows="6"
              value={translatedText}
              readOnly
              placeholder="Translation will appear here..."
              className="bg-gray-800 text-gray-300 p-4 rounded-xl w-full flex-1 border border-gray-700"
            />

            {emotion && (
              <div className="mt-3 bg-[#0f172a] p-3 rounded-lg border border-gray-700 text-sm flex items-center justify-between">
                <p className="text-gray-300">
                  Emotion:{" "}
                  <span className="font-semibold text-blue-400">
                    {EMOJI[emotion] || "🎭"} {emotion}
                  </span>
                  {emotionScore && (
                    <span className="opacity-80">
                      {" "}
                      ({(emotionScore * 100).toFixed(1)}%)
                    </span>
                  )}
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Primary actions: translate + audio */}
        <div className="flex flex-wrap justify-center mt-8 gap-3">
          <button
            disabled={loadingTranslate}
            onClick={PostAxios}
            className={`${
              loadingTranslate
                ? "bg-blue-800 cursor-not-allowed"
                : "bg-blue-600 hover:bg-blue-500"
            } text-white font-semibold px-6 py-2 rounded-lg flex items-center gap-2`}
          >
            {loadingTranslate ? (
              <>
                <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
                Translating...
              </>
            ) : (
              "Translate"
            )}
          </button>

          {audioPath && TTS_SUPPORTED.includes(LANGUAGE_MAP[toLang]) && (
            <button
              disabled={loadingAudio}
              onClick={PlayAudio}
              className={`${
                loadingAudio
                  ? "bg-gray-700 cursor-not-allowed"
                  : "bg-gray-800 hover:bg-gray-700"
              } text-white px-5 py-2 rounded-lg flex items-center gap-2`}
            >
              {loadingAudio ? (
                <>
                  <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
                  Playing...
                </>
              ) : (
                <>
                  <FaPlay size={16} />
                  <span className="font-semibold text-sm">
                    Play Translated Audio
                  </span>
                </>
              )}
            </button>
          )}
        </div>

        {/* Advanced tools bar + split view */}
        {translatedText && (
          <div className="mt-10 border-t border-gray-800 pt-6">
            <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 mb-4">
              <div>
                <h2 className="text-lg font-semibold text-blue-300">
                  Advanced Tools
                </h2>
                <p className="text-xs text-gray-400">
                  Refine tone and explore cultural context for this sentence.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <select
                  value={style}
                  onChange={(e) => setStyle(e.target.value)}
                  className="bg-gray-800 text-gray-200 text-sm px-3 py-2 rounded-lg border border-gray-700"
                >
                  <option value="">Choose tone/emotion...</option>
                  {STYLES.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>

                <button
                  onClick={handleRewrite}
                  disabled={!style || loadingRewrite}
                  className={`${
                    !style || loadingRewrite
                      ? "bg-purple-900 cursor-not-allowed"
                      : "bg-purple-600 hover:bg-purple-500"
                  } text-white text-sm font-semibold px-4 py-2 rounded-lg`}
                >
                  {loadingRewrite ? "Rewriting..." : "Rewrite in Tone"}
                </button>

                <button
                  onClick={handleFeedback}
                  disabled={loadingFeedback}
                  className={`${
                    loadingFeedback
                      ? "bg-emerald-900 cursor-not-allowed"
                      : "bg-emerald-600 hover:bg-emerald-500"
                  } text-white text-sm font-semibold px-4 py-2 rounded-lg`}
                >
                  {loadingFeedback ? "Loading insight..." : "Cultural Insight"}
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* Styled rewrite panel */}
              <div className="bg-[#050816] rounded-xl border border-gray-800 p-4 flex flex-col">
                <h3 className="text-sm font-semibold text-gray-200 mb-2">
                  Styled Rewrite ({toLang})
                </h3>
                <textarea
                  rows="7"
                  value={rewrittenText}
                  readOnly
                  placeholder={
                    style
                      ? "Click 'Rewrite in Tone' to generate a styled translation..."
                      : "Select a tone and click 'Rewrite in Tone'..."
                  }
                  className="bg-transparent text-gray-200 p-3 rounded-lg border border-gray-700 flex-1 resize-none text-sm"
                />
              </div>

              {/* Cultural insight panel */}
              <div className="bg-[#050816] rounded-xl border border-gray-800 p-4 flex flex-col">
                <h3 className="text-sm font-semibold text-gray-200 mb-2">
                  Cultural & Linguistic Insight ({fromLang})
                </h3>
                <textarea
                  rows="7"
                  value={feedback}
                  readOnly
                  placeholder="Click 'Cultural Insight' to see notes and fun facts about this sentence..."
                  className="bg-transparent text-gray-300 p-3 rounded-lg border border-gray-700 flex-1 resize-none text-sm"
                />
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
