# Lingua Bridge

A multilingual chat and translation app. The **frontend** (React + Vite) talks to a **backend** (Python FastAPI) that translates text, detects language and emotion, gives style and cultural feedback through Gemini, and serves real-time group chat over WebSockets.

```
.
├── backend/    FastAPI service (translation, feedback, chat history, WebSocket chat)
└── frontend/   React 19 + Vite + Tailwind web app
```

## Features

- **Text translation** between Indian and major world languages (Hindi, Bengali, Marathi, Telugu, Tamil, Gujarati, Kannada, Malayalam, Punjabi, Odia, Urdu, English, French, Spanish, German, Japanese, Korean, Arabic and more), using Hugging Face translation models with NLLB language codes.
- **Language and emotion detection** (`langdetect`, `j-hartmann/emotion-english-distilroberta-base`).
- **Style rewrite and cultural feedback** powered by the Gemini API.
- **Global chat** with live translation over a WebSocket, plus stored chat history (PostgreSQL).
- **Text-to-speech** audio of translated text (gTTS), downloadable from the API.

Frontend pages: Home, Translate, Conversation, Global Chat, About.

## Backend

Requirements: Python 3.10+, ffmpeg, PostgreSQL (for chat history). A GPU is optional; the Dockerfile uses a CUDA PyTorch image.

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Set these environment variables (see [`backend/.env.example`](backend/.env.example)). The app reads real environment variables and does not load a `.env` file by itself.

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini API key for style rewrite and cultural feedback. Without it these return a "key missing" message. |
| `DATABASE_URL` | SQLAlchemy URL for chat history. Defaults to `postgresql+psycopg2://postgres:postgres@localhost:5432/linguabridge`. |

Run it:

```bash
python -m uvicorn main:app --reload --port 8000
```

Or with Docker:

```bash
docker build -t lingua-backend backend
docker run -p 8000:8000 --env-file backend/.env lingua-backend
```

The first run downloads the translation and emotion models from Hugging Face, so it takes a while.

### API

| Method | Path | Description |
|---|---|---|
| `POST` | `/translate-text` | Translate text to a target language |
| `GET` | `/download-audio/{filename}` | Download generated speech audio |
| `POST` | `/rewrite-style` | Rewrite text in a chosen style (Gemini) |
| `POST` | `/cultural-feedback` | Cultural feedback on a message (Gemini) |
| `GET` | `/chat/history` | Stored chat messages |
| `WS` | `/ws/chat/{chat_id}` | Real-time chat (the frontend uses `global`) |

## Frontend

Requirements: Node.js 18+.

```bash
cd frontend
npm install
npm run dev
```

The app expects the backend at `http://localhost:8000` (REST) and `ws://127.0.0.1:8000` (chat). Change the REST URL in [`frontend/src/api/axiosinstance.js`](frontend/src/api/axiosinstance.js) and the WebSocket URL in [`frontend/src/pages/GlobalChat.jsx`](frontend/src/pages/GlobalChat.jsx) if you host it elsewhere.

Other scripts: `npm run build` (production build), `npm run preview`.

## Known gaps

- The Conversation page posts audio to `/translate-audio`, but the backend does not implement that route yet.
- `backend/mp3.py` and `backend/text_translator_api.py` are standalone helper scripts and are not used by `main.py`.
- CORS allows all origins; restrict it before deploying.

## History

The frontend was developed in the separate `Anveshana` repository and merged here so the app lives in one place.
