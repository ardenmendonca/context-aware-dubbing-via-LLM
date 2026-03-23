

import asyncio
import json
import os
import re
import subprocess
from pathlib import Path

from openai import OpenAI

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

GROQ_API_KEY  = os.environ["GROQ_API_KEY"]
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

GROQ_MODEL_CHAIN = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
]

LANGUAGES = {
    "hindi":      {"code": "hi", "name": "Hindi",      "voice": "hi-IN-MadhurNeural"},
    "spanish":    {"code": "es", "name": "Spanish",    "voice": "es-ES-AlvaroNeural"},
    "portuguese": {"code": "pt", "name": "Portuguese", "voice": "pt-BR-AntonioNeural"},
}

SILENCE_THRESHOLD_SECS = 2.0  # gaps longer than this get a slo-mo summary
TTS_WORDS_PER_SEC      = 2.2  # conservative TTS pace for word budget calculation

FILLER_ONLY = {"okay", "ok", "right", "alright", "yes", "yeah", "hmm", "uh", "um", "er"}

client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)



def run_cmd(cmd: list) -> str:
    result = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return result.stdout


def fmt_time(s: float) -> str:
    ms = int((s % 1) * 1000)
    return f"{int(s//3600):02}:{int((s%3600)//60):02}:{int(s%60):02},{ms:03}"


def get_duration(path: str) -> float:
    out = run_cmd([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ])
    return float(out.strip())


def probe_streams(path: str) -> dict:
    out = run_cmd(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", path])
    streams = json.loads(out).get("streams", [])
    return {
        "has_video": any(s["codec_type"] == "video" for s in streams),
        "has_audio": any(s["codec_type"] == "audio" for s in streams),
    }


def groq_call(messages: list, max_tokens: int = 1024) -> str:
    for model in GROQ_MODEL_CHAIN:
        try:
            resp = client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens)
            return resp.choices[0].message.content
        except Exception as e:
            print(f"  ⚠ {model} failed ({e}), trying next...")
    raise RuntimeError("All Groq models failed.")


def estimate_max_words(duration_secs: float) -> int:
    return max(5, int(duration_secs * TTS_WORDS_PER_SEC * 0.85))


# ---------------------------------------------------------------------------
# Step 1 — Extract audio
# ---------------------------------------------------------------------------

def extract_audio(video_path: str, out_dir: str) -> str:
    out_path = str(Path(out_dir) / "audio.wav")
    run_cmd([
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        out_path,
    ])
    return out_path


# ---------------------------------------------------------------------------
# Step 2 — Transcribe + detect silences
# ---------------------------------------------------------------------------

def clean_segments(segments: list) -> list:
    import unicodedata

    def normalise(t):
        t = unicodedata.normalize("NFKC", t.lower())
        return re.sub(r"[.,!? ]+", " ", t).strip()

    counting   = {"one","two","three","four","five","six","ek","do","teen","chaar","dos","tres"}
    seen_texts = set()
    cleaned    = []

    for seg in segments:
        text     = seg["text"].strip()
        duration = seg["end"] - seg["start"]
        words    = text.lower().split()
        norm     = normalise(text)

        if duration < 1.0:
            continue
        if len(words) <= 2 and all(w.strip(".,!?") in FILLER_ONLY for w in words):
            continue
        if len(words) == 1 and words[0].strip(".,") in counting:
            continue
        if norm in seen_texts:
            continue

        seen_texts.add(norm)
        cleaned.append(seg)

    return cleaned


def transcribe(audio_path: str, video_duration: float) -> tuple:
    try:
        import whisper
    except ImportError:
        raise ImportError("pip install openai-whisper torch")

    result = whisper.load_model("base").transcribe(audio_path, word_timestamps=False)

    raw_segments = [
        {"start": s["start"], "end": s["end"], "text": s["text"].strip()}
        for s in result["segments"] if s["text"].strip()
    ]

    # Detect gaps from raw segments before cleaning
    silence_gaps = []
    prev_end = 0.0
    for seg in raw_segments:
        if seg["start"] - prev_end >= SILENCE_THRESHOLD_SECS:
            silence_gaps.append({"start": prev_end, "end": seg["start"]})
        prev_end = seg["end"]
    if video_duration - prev_end >= SILENCE_THRESHOLD_SECS:
        silence_gaps.append({"start": prev_end, "end": video_duration})

    speech_segments = clean_segments(raw_segments)
    print(f"  {len(speech_segments)} speech segments, {len(silence_gaps)} silence gaps")

    return speech_segments, silence_gaps


# ---------------------------------------------------------------------------
# Step 3 — Enhance instructions
# ---------------------------------------------------------------------------

def enhance(speech_segments: list) -> list:
    seg_list = "\n".join(
        f"{i+1}. [duration: {s['end']-s['start']:.1f}s, max {estimate_max_words(s['end']-s['start'])} words] {s['text']}"
        for i, s in enumerate(speech_segments)
    )

    raw = groq_call(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert cricket coach writing enhanced dubbed commentary for a video. "
                    "Each line shows the coach's original instruction with [duration: Xs, max N words]. "
                    "Write one clear English sentence that faithfully conveys what the coach said "
                    "and adds a brief reason why — within the word limit. "
                    "Under 2s: rephrase clearly, no additions. "
                    "Over 2s: add a short 'because' or 'so that' clause. "
                    "Never invent content or use filler like 'be ready' or 'stay prepared'. "
                    'Return ONLY a JSON array: [{"id": 1, "enhanced": "...", "words": N}].'
                ),
            },
            {"role": "user", "content": f"Enhance these instructions:\n\n{seg_list}"},
        ],
        max_tokens=2048,
    )

    try:
        enhanced_map = {e["id"]: e["enhanced"] for e in json.loads(raw.strip().strip("```json").strip("```").strip())}
    except Exception as ex:
        print(f"  ⚠ Enhancement parse failed ({ex}), using originals")
        enhanced_map = {}

    result = []
    for i, seg in enumerate(speech_segments):
        duration  = seg["end"] - seg["start"]
        max_words = estimate_max_words(duration)
        enhanced  = enhanced_map.get(i + 1, seg["text"])
        words     = enhanced.split()
        if len(words) > max_words:
            enhanced = " ".join(words[:max_words])
        result.append({
            "start":    seg["start"],
            "end":      seg["end"],
            "duration": round(duration, 2),
            "original": seg["text"],
            "enhanced": enhanced,
        })

    return result


# ---------------------------------------------------------------------------
# Step 4 — Generate slo-mo summaries
# ---------------------------------------------------------------------------

def summarise_gaps(silence_gaps: list, enhanced_segments: list) -> list:
    if not silence_gaps:
        return []

    results = []
    for gap in silence_gaps:
        context = [s for s in enhanced_segments if s["end"] <= gap["start"]][-3:]

        if not context:
            results.append({**gap, "summary": "Watch the technique carefully."})
            continue

        gap_duration = gap["end"] - gap["start"]
        max_words    = int(gap_duration * 2.5 * 0.8)

        raw = groq_call(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a cricket coach. "
                        f"Write a summary of what to watch for in the slow-motion demo — max {max_words} words. "
                        f"It will be spoken in {gap_duration:.0f} seconds. Be direct and visual."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Coach just said: {' | '.join(s['enhanced'] for s in context)}\n\nWrite the summary:",
                },
            ],
            max_tokens=150,
        )

        words = raw.strip().split()
        results.append({**gap, "summary": " ".join(words[:max_words]) if len(words) > max_words else raw.strip()})

    return results


# ---------------------------------------------------------------------------
# Step 5 — Translate (context-aware, full session)
# ---------------------------------------------------------------------------

def translate(enhanced_segments: list, silence_summaries: list, lang_name: str) -> tuple:
    full_context = "FULL COACHING SESSION (English):\n" + "\n".join(
        f"[{s['start']:.0f}s-{s['end']:.0f}s] {s['original']}" for s in enhanced_segments
    )
    speech_items = "\n".join(
        f"SPEECH-{i+1} [{s['start']:.0f}s-{s['end']:.0f}s] ({s['end']-s['start']:.0f}s): {s['enhanced']}"
        for i, s in enumerate(enhanced_segments)
    )
    silence_items = "\n".join(
        f"SILENCE-{i+1} [{s['start']:.0f}s-{s['end']:.0f}s]: {s['summary']}"
        for i, s in enumerate(silence_summaries)
    )

    hindi_guidance = (
        "Write ALL Hindi in Devanagari script (देवनागरी) — NOT Roman transliteration. "
        "Modern conversational style, like a young Indian cricket coach on YouTube. "
        "Keep English sports terms as-is (grip, stance, impact, front foot, balance). "
    ) if lang_name == "Hindi" else ""

    raw = groq_call(
        messages=[
            {
                "role": "system",
                "content": (
                    f"You are dubbing a cricket coaching video into {lang_name}. "
                    "Read the full session for context, then write natural dubbed lines that: "
                    "capture coaching intent (not literal translation), flow with the session arc, "
                    "feel like live encouragement when the coach guides the student, "
                    "and fit each line's time window. "
                    + hindi_guidance +
                    'Return ONLY a JSON array covering ALL segments including SILENCE ones: '
                    '[{"id": "SPEECH-1", "text": "..."}, {"id": "SILENCE-1", "text": "..."}]. No markdown.'
                ),
            },
            {
                "role": "user",
                "content": f"{full_context}\n\nSPEECH SEGMENTS:\n{speech_items}\n\nSLO-MO SEGMENTS:\n{silence_items}",
            },
        ],
        max_tokens=4096,
    )

    try:
        id_map = {item["id"]: item["text"] for item in json.loads(raw.strip().strip("```json").strip("```").strip())}
    except Exception as ex:
        print(f"  ⚠ Parse failed ({ex}), using enhanced text")
        id_map = {}

    t_speech = [{**seg, "translated": id_map.get(f"SPEECH-{i+1}", seg["enhanced"])}
                for i, seg in enumerate(enhanced_segments)]

    t_silence = []
    for i, gap in enumerate(silence_summaries):
        translated = id_map.get(f"SILENCE-{i+1}", "").strip().strip("[]").strip()
        if not translated:
            print(f"  ⚠ SILENCE-{i+1} missing — retrying...")
            translated = groq_call(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"Translate into {lang_name}. "
                            + ("Devanagari script only, modern conversational Hindi. " if lang_name == "Hindi" else "")
                            + "Return only the translated text."
                        ),
                    },
                    {"role": "user", "content": gap["summary"]},
                ],
                max_tokens=300,
            ).strip()
        t_silence.append({**gap, "translated": translated})

    return t_speech, t_silence


# ---------------------------------------------------------------------------
# Step 6 — TTS
# ---------------------------------------------------------------------------

async def _tts(text: str, voice: str, path: str) -> None:
    try:
        import edge_tts
    except ImportError:
        raise ImportError("pip install edge-tts")
    text = text.strip().strip("[]").strip()
    if not text:
        raise ValueError("empty text")
    await edge_tts.Communicate(text, voice).save(path)


def synthesise(t_speech: list, t_silence: list, voice: str, out_dir: str) -> tuple:
    seg_dir = Path(out_dir) / "segments"
    seg_dir.mkdir(exist_ok=True)

    speech_audio, silence_audio = [], []

    for i, seg in enumerate(t_speech):
        path = str(seg_dir / f"speech_{i:03d}.mp3")
        asyncio.run(_tts(seg["translated"], voice, path))
        speech_audio.append({**seg, "audio_path": path})

    for i, gap in enumerate(t_silence):
        path = str(seg_dir / f"silence_{i:03d}.mp3")
        try:
            asyncio.run(_tts(gap["translated"], voice, path))
            silence_audio.append({**gap, "audio_path": path})
        except Exception as e:
            print(f"  ⚠ Silence {i} skipped: {e}")

    return speech_audio, silence_audio


# ---------------------------------------------------------------------------
# Step 7 — Assemble audio track
# ---------------------------------------------------------------------------

def assemble(speech_audio: list, silence_audio: list, video_duration: float, out_dir: str, lang_name: str) -> str:
    from pydub import AudioSegment

    track       = AudioSegment.silent(duration=int(video_duration * 1000) + 5000)
    last_end_ms = 0

    for seg in speech_audio:
        try:
            audio    = AudioSegment.from_mp3(seg["audio_path"])
            start_ms = max(int(seg["start"] * 1000), last_end_ms + 150)
            audio    = audio.fade_in(80).fade_out(80)
            track    = track.overlay(audio, position=start_ms)
            last_end_ms = start_ms + len(audio)
        except Exception as e:
            print(f"  ⚠ {seg['start']:.1f}s skipped: {e}")

    for gap in silence_audio:
        try:
            audio        = AudioSegment.from_mp3(gap["audio_path"])
            gap_end_ms   = int(gap["end"] * 1000)
            start_ms     = max(int(gap["start"] * 1000), gap_end_ms - len(audio) - 200)
            audio        = audio.fade_in(100).fade_out(150)
            track        = track.overlay(audio, position=start_ms)
        except Exception as e:
            print(f"  ⚠ Gap {gap['start']:.1f}s skipped: {e}")

    target_ms = int(video_duration * 1000)
    track     = track[:target_ms] if len(track) > target_ms else track + AudioSegment.silent(duration=target_ms - len(track))

    out_path = str(Path(out_dir) / f"dubbed_{lang_name}.mp3")
    track.export(out_path, format="mp3")
    return out_path


# ---------------------------------------------------------------------------
# Step 8 — Overlay audio
# ---------------------------------------------------------------------------

def overlay_audio(video_path: str, audio_path: str, lang_name: str, out_dir: str) -> str:
    out_path = str(Path(out_dir) / f"video_{lang_name}_dubbed.mp4")
    run_cmd([
        "ffmpeg", "-y",
        "-i", video_path, "-i", audio_path,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        out_path,
    ])
    if not probe_streams(out_path)["has_audio"]:
        raise RuntimeError(f"No audio in output: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Step 9 — Subtitles
# ---------------------------------------------------------------------------

def create_srt(t_speech: list, t_silence: list, lang_code: str, out_dir: str) -> str:
    srt_path = str(Path(out_dir) / f"subtitles_{lang_code}.srt")

    segs = sorted(
        [{"start": s["start"], "end": s["end"], "text": s["translated"]} for s in t_speech] +
        [{"start": s["start"] + 0.5, "end": s["end"], "text": f"[ {s['translated']} ]"} for s in t_silence],
        key=lambda x: x["start"]
    )

    lines = [f"{i+1}\n{fmt_time(s['start'])} --> {fmt_time(s['end'])}\n{s['text']}\n" for i, s in enumerate(segs)]
    Path(srt_path).write_text("\n".join(lines), encoding="utf-8")
    return srt_path


def burn_subtitles(video_path: str, srt_path: str, lang_name: str, out_dir: str) -> str:
    out_path    = str(Path(out_dir) / f"video_{lang_name}_subtitled.mp4")
    srt_escaped = srt_path.replace("\\", "/").replace(":", "\\:")
    style       = "FontSize=12,PrimaryColour=&HFFFFFF,OutlineColour=&H000000,Outline=1,Bold=0,Alignment=2,MarginV=8"
    run_cmd([
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"subtitles={srt_escaped}:force_style='{style}'",
        "-c:a", "copy", out_path,
    ])
    return out_path


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run(video_path: str, out_dir: str = "output") -> dict:
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    print("\n📢 Step 1: Extracting audio...")
    audio_path     = extract_audio(video_path, out_dir)
    video_duration = get_duration(video_path)

    print("\n🎙  Step 2: Transcribing...")
    speech_segments, silence_gaps = transcribe(audio_path, video_duration)
    Path(out_dir, "speech_segments.json").write_text(json.dumps(speech_segments, indent=2), encoding="utf-8")
    Path(out_dir, "silence_gaps.json").write_text(json.dumps(silence_gaps, indent=2), encoding="utf-8")

    print("\n✨ Step 3: Enhancing instructions...")
    enhanced_segments = enhance(speech_segments)
    seen, deduped = set(), []
    for seg in enhanced_segments:
        key = seg["enhanced"].lower().strip(".,!? ")
        if key not in seen:
            seen.add(key)
            deduped.append(seg)
    enhanced_segments = deduped
    Path(out_dir, "enhanced_segments.json").write_text(json.dumps(enhanced_segments, indent=2), encoding="utf-8")

    print("\n🎬 Step 4: Generating slo-mo summaries...")
    silence_summaries = summarise_gaps(silence_gaps, enhanced_segments)
    Path(out_dir, "silence_summaries.json").write_text(json.dumps(silence_summaries, indent=2), encoding="utf-8")

    results = {}

    for lang_name, lang_info in LANGUAGES.items():
        lang_code, lang_display, voice = lang_info["code"], lang_info["name"], lang_info["voice"]

        print(f"\n🌍 {lang_display}")
        lang_out = str(Path(out_dir) / lang_name)
        Path(lang_out).mkdir(parents=True, exist_ok=True)

        t_speech, t_silence = translate(enhanced_segments, silence_summaries, lang_display)
        Path(lang_out, f"translated_{lang_code}.json").write_text(json.dumps(t_speech, indent=2), encoding="utf-8")

        speech_audio, silence_audio = synthesise(t_speech, t_silence, voice, lang_out)
        dubbed_audio    = assemble(speech_audio, silence_audio, video_duration, lang_out, lang_name)
        dubbed_video    = overlay_audio(video_path, dubbed_audio, lang_name, lang_out)
        srt_path        = create_srt(t_speech, t_silence, lang_code, lang_out)
        subtitled_video = burn_subtitles(dubbed_video, srt_path, lang_name, lang_out)

        results[lang_name] = {"dubbed": dubbed_video, "subtitled": subtitled_video, "srt": srt_path}

    Path(out_dir, "results.json").write_text(json.dumps(results, indent=2))
    print(f"\n✅ Done — {out_dir}/")
    return results


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python pipeline.py <video.mp4> [output_dir]")
        sys.exit(1)
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "output")