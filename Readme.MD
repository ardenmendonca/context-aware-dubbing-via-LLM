# Striide Cricket Video Pipeline

Automatically dubs and subtitles cricket coaching videos into **Hindi, Spanish, and Portuguese** using AI — with contextual enhancement, not just translation.

---

## What it does

Takes a cricket coaching video in English and produces three fully dubbed versions, one per language. For each language:

- Every coaching instruction is **enhanced** with a brief explanation of why it matters, then dubbed at the exact timestamp the coach spoke it
- Silent sections (slo-mo demos, student practice pauses) are **automatically detected** and filled with a contextual summary of what was just taught
- Subtitles are **burned in** at the bottom of the video in the target language

---

## Pipeline flowchart

```mermaid
flowchart TD
    A([Video .mp4]) --> B[FFmpeg\nExtract audio]
    B --> C[Whisper\nTranscribe + detect silences]
    C --> D{Segment type?}
    D -->|speech| E[Groq\nEnhance instruction\n+ word budget]
    D -->|silence gap| F[Groq\nGenerate slo-mo summary]
    E --> G[Groq\nContext-aware translation\nHindi / Spanish / Portuguese]
    F --> G
    G --> H[edge-tts\nSynthesise each segment]
    H --> I[pydub\nAssemble audio track\nat exact timestamps]
    I --> J[FFmpeg\nOverlay audio onto video]
    J --> K[FFmpeg\nBurn subtitles]
    K --> L([Dubbed + subtitled .mp4])
```

---

## Setup

### 1. Install FFmpeg

```cmd
# Windows
winget install ffmpeg

# macOS
brew install ffmpeg

# Linux
sudo apt-get install ffmpeg
```

### 2. Install Python dependencies

```cmd
pip install openai-whisper torch openai edge-tts pydub
```

> First run downloads the Whisper `base` model (~140MB) automatically.

### 3. Set your Groq API key

Get a free key at **https://console.groq.com** (no credit card required).

```cmd
# Windows
set GROQ_API_KEY=your_key_here

# macOS / Linux
export GROQ_API_KEY=your_key_here
```

---

## Running

```cmd
python pipeline.py your_video_path 
```

Custom output folder:

```cmd
python pipeline.py your_video_path my_outputs
```

To run only one language (faster for testing), comment out the others in `pipeline.py` around line 53:

```python
LANGUAGES = {
    "hindi":      {"code": "hi", "name": "Hindi", "voice": "hi-IN-MadhurNeural"},
    # "spanish":    {"code": "es", "name": "Spanish", "voice": "es-ES-AlvaroNeural"},
    # "portuguese": {"code": "pt", "name": "Portuguese", "voice": "pt-BR-AntonioNeural"},
}
```

---

## Output structure

```
output/
├── audio.wav                         Raw extracted audio
├── speech_segments.json              Cleaned speech segments with timestamps
├── silence_gaps.json                 Detected silence/slo-mo windows
├── enhanced_segments.json            AI-enhanced English instructions
├── silence_summaries.json            AI-generated slo-mo summaries
│
├── hindi/
│   ├── translated_speech_hi.json     Hindi dubbed script with timestamps
│   ├── segments/                     Individual TTS audio clips
│   │   ├── speech_000.mp3
│   │   ├── speech_001.mp3
│   │   └── silence_000.mp3
│   ├── dubbed_hindi.mp3              Assembled Hindi audio track
│   ├── video_hindi_dubbed.mp4        Video with Hindi audio (no subtitles)
│   ├── subtitles_hi.srt              Hindi SRT subtitle file
│   └── video_hindi_subtitled.mp4     ✅ Final video — Hindi audio + subtitles
│
├── spanish/                          Same structure as hindi/
├── portuguese/                       Same structure as hindi/
└── results.json                      Manifest of all output paths
```

### Which file to use

| File | Use case |
|---|---|
| `video_hindi_subtitled.mp4` | Main deliverable — dubbed audio + subtitles |
| `video_hindi_dubbed.mp4` | Dubbed audio only, no subtitles |
| `subtitles_hi.srt` | Subtitle file to attach separately |
| `dubbed_hindi.mp3` | Audio track only |

---

## Tweakable settings

All at the top of `pipeline.py`:

| Setting | Where | Default | What it controls |
|---|---|---|---|
| `SILENCE_THRESHOLD_SECS` | Top of file, Config section | `2.0` | Minimum gap (seconds) to treat as slo-mo/demo. Raise for videos with many short pauses. |
| `TTS_WORDS_PER_SEC` | Top of file, Config section | `2.2` | Assumed TTS speaking pace. Lower = shorter dubbing, safer timing. |
| Word budget buffer | Inside `estimate_max_words()` | `0.85` | Fraction of each time window used for speech. Lower = shorter, safer. |
| Slo-mo summary budget | Inside `summarise_gaps()` | `2.5 × 0.8` | Words/sec × buffer for gap summaries. |
| Min segment duration | Inside `clean_segments()` | `1.0s` | Segments shorter than this are skipped. Lower for fast-paced videos. |
| Subtitle font size | Inside `burn_subtitles()` | `12` | Change `FontSize=12` to adjust. |
| Subtitle margin | Inside `burn_subtitles()` | `8` | `MarginV=8` — distance from bottom edge. |
| Languages | Top of file, Config section | HI, ES, PT | Comment out languages to skip them. |
| TTS voices | Top of file, Config section | Madhur/Alvaro/Antonio | Run `edge-tts --list-voices` to see all options. |
| Groq model chain | Top of file, Config section | llama-3.3-70b first | Falls back automatically if rate limited. |

---

## How it works

### Phase 1 — Input processing

1. **FFmpeg** extracts audio as a 16kHz mono WAV
2. **Whisper** (runs locally, free) transcribes into segments with exact timestamps
3. Silence gaps ≥ `SILENCE_THRESHOLD_SECS` are marked as slo-mo/demo windows — detected from raw Whisper output before cleaning so gaps reflect actual audio
4. Segments are cleaned — filler words (`Okay`, `Right`), counting (`One, Two, Three`), duplicates, and segments under 1 second are removed

### Phase 2 — AI enhancement (Groq free tier)

5. **Enhance** — each instruction is sent to Groq with its time window and word budget (`duration × 2.2 × 0.85`). The LLM adds a "why it matters" clause while staying within the word limit so TTS never overruns the window
6. **Silence summaries** — for each gap, Groq looks at the last 3 instructions before it and writes a summary of what to watch for. Word count is calculated from the gap duration (`gap_duration × 2.5 × 0.8`) so it always fits
7. **Context-aware translation** — the full session is sent to Groq in one call per language (not line by line) so the LLM understands the coaching arc: intro → technique → demo → student practice. It writes natural dubbed lines, not literal translations

### Phase 3 — Assembly (all local, free)

8. **edge-tts** synthesises each segment as an MP3 using Microsoft's free neural voices
9. **pydub** assembles clips onto a silent base track at exact original timestamps, with 80ms fade-in/out on each clip. Silence summaries are anchored to the gap end (`gap_end - audio_duration - 200ms`) so they always finish before the gap closes. Track is padded to exact video duration so nothing freezes at the end
10. **FFmpeg** overlays the audio onto the video, then burns subtitles in at the bottom (`FontSize=12`, `MarginV=8`)

---

## Common issues

**`503 WSServerHandshakeError` from edge-tts**
Microsoft's TTS server was temporarily unavailable. Wait a minute and rerun. If persistent: `pip install --upgrade edge-tts`

**`FP16 is not supported on CPU` warning**
Not an error — Whisper falling back to FP32 on CPU. Transcription works fine.

**Subtitles in Roman script instead of Devanagari**
Delete `output/hindi/` and rerun. The prompt now explicitly requests Devanagari — old cached JSON may have Roman transliteration from a previous run.

**Audio overlap**
If segments overlap, lower `TTS_WORDS_PER_SEC` from `2.2` to `2.0` to reduce word budgets.


---

## Tech stack — all free

| Component | Tool |
|---|---|
| Audio extraction | FFmpeg |
| Transcription + timestamps | OpenAI Whisper (local, offline) |
| Enhancement + translation | Groq (`llama-3.3-70b-versatile`, free tier) |
| Text-to-speech | edge-tts (Microsoft neural voices) |
| Audio assembly | pydub |
| Video processing + subtitles | FFmpeg |"# context-aware-dubbing-via-LLM" 
