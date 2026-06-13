#!/usr/bin/env python3
"""
YouTube Summary Generator
Fetches a YouTube video's transcript and generates a concise summary using
whichever LLM provider has an API key configured in the .env file.

Supported providers (auto-detected from .env):
  OpenRouter, OpenAI, Gemini, Anthropic (Claude), DeepSeek, Qwen
"""

import os
import sys
import re
import json
import textwrap
from argparse import ArgumentParser

try:
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:
    print("❌ Missing dependency: youtube-transcript-api")
    print("   Install it with: pip install youtube-transcript-api")
    sys.exit(1)

try:
    import requests
except ImportError:
    print("❌ Missing dependency: requests")
    print("   Install it with: pip install requests")
    sys.exit(1)

try:
    from dotenv import load_dotenv
except ImportError:
    print("❌ Missing dependency: python-dotenv")
    print("   Install it with: pip install python-dotenv")
    sys.exit(1)

load_dotenv()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_CHARS_PER_CHUNK = 100_000  # ~25k tokens — safe for most models
REQUEST_TIMEOUT = 120  # seconds


# ---------------------------------------------------------------------------
# Provider Registry
# ---------------------------------------------------------------------------
# Each provider is a dict with:
#   name        – human-readable label
#   env_key     – the .env variable that holds the API key
#   model       – default model identifier
#   builder     – function(api_key, model, prompt) -> (url, headers, payload)
#   extractor   – function(json_response) -> str | None
# ---------------------------------------------------------------------------

def _build_openai_compat(url_base, api_key, model, prompt, extra_headers=None):
    """Build request parts for any OpenAI-compatible chat/completions API."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    return url_base, headers, payload


def _extract_openai_compat(data):
    """Extract the assistant message from an OpenAI-compatible response."""
    if "error" in data:
        err = data["error"]
        msg = err.get("message", err) if isinstance(err, dict) else err
        return None, f"API error: {msg}"
    try:
        return data["choices"][0]["message"]["content"], None
    except (KeyError, IndexError):
        return None, f"Unexpected response format: {json.dumps(data)[:200]}"


# --- Individual provider builders ---

def _build_openrouter(api_key, model, prompt):
    return _build_openai_compat(
        "https://openrouter.ai/api/v1/chat/completions",
        api_key, model, prompt,
    )

def _build_openai(api_key, model, prompt):
    return _build_openai_compat(
        "https://api.openai.com/v1/chat/completions",
        api_key, model, prompt,
    )

def _build_deepseek(api_key, model, prompt):
    return _build_openai_compat(
        "https://api.deepseek.com/v1/chat/completions",
        api_key, model, prompt,
    )

def _build_qwen(api_key, model, prompt):
    return _build_openai_compat(
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
        api_key, model, prompt,
    )

def _build_gemini(api_key, model, prompt):
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/"
        f"models/{model}:generateContent?key={api_key}"
    )
    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
    }
    return url, headers, payload

def _extract_gemini(data):
    if "error" in data:
        err = data["error"]
        msg = err.get("message", err) if isinstance(err, dict) else err
        return None, f"Gemini API error: {msg}"
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"], None
    except (KeyError, IndexError):
        return None, f"Unexpected Gemini response: {json.dumps(data)[:200]}"

def _build_anthropic(api_key, model, prompt):
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": prompt}],
    }
    return url, headers, payload

def _extract_anthropic(data):
    if "error" in data:
        err = data["error"]
        msg = err.get("message", err) if isinstance(err, dict) else err
        return None, f"Anthropic API error: {msg}"
    try:
        # Anthropic returns content as a list of blocks
        blocks = data["content"]
        texts = [b["text"] for b in blocks if b.get("type") == "text"]
        return "\n".join(texts), None
    except (KeyError, IndexError, TypeError):
        return None, f"Unexpected Anthropic response: {json.dumps(data)[:200]}"


# Provider registry — order defines auto-selection priority
PROVIDERS = [
    {
        "name": "OpenRouter",
        "env_key": "OPENROUTER_API_KEY",
        "model": "openai/gpt-oss-120b:free",
        "builder": _build_openrouter,
        "extractor": _extract_openai_compat,
    },
    {
        "name": "OpenAI",
        "env_key": "OPENAI_API_KEY",
        "model": "gpt-4o-mini",
        "builder": _build_openai,
        "extractor": _extract_openai_compat,
    },
    {
        "name": "Gemini",
        "env_key": "GEMINI_API_KEY",
        "model": "gemini-2.0-flash",
        "builder": _build_gemini,
        "extractor": _extract_gemini,
    },
    {
        "name": "Anthropic",
        "env_key": "ANTHROPIC_API_KEY",
        "model": "claude-sonnet-4-20250514",
        "builder": _build_anthropic,
        "extractor": _extract_anthropic,
    },
    {
        "name": "DeepSeek",
        "env_key": "DEEPSEEK_API_KEY",
        "model": "deepseek-chat",
        "builder": _build_deepseek,
        "extractor": _extract_openai_compat,
    },
    {
        "name": "Qwen",
        "env_key": "QWEN_API_KEY",
        "model": "qwen-plus",
        "builder": _build_qwen,
        "extractor": _extract_openai_compat,
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def log(message: str) -> None:
    """Print a status message to stderr so stdout stays clean for the summary."""
    print(message, file=sys.stderr)


def detect_provider(force: str | None = None) -> tuple[dict, str]:
    """
    Auto-detect which provider to use based on available API keys.
    Returns (provider_dict, api_key).
    If *force* is given, only that provider is considered.
    """
    if force:
        force_lower = force.lower().strip()
        for p in PROVIDERS:
            if p["name"].lower() == force_lower:
                key = os.getenv(p["env_key"], "").strip()
                if not key:
                    log(f"❌ Provider '{p['name']}' selected but {p['env_key']} is not set in .env")
                    sys.exit(1)
                return p, key
        valid = ", ".join(p["name"] for p in PROVIDERS)
        log(f"❌ Unknown provider: '{force}'")
        log(f"   Available providers: {valid}")
        sys.exit(1)

    # Auto-detect: pick the first provider with a non-empty key
    for p in PROVIDERS:
        key = os.getenv(p["env_key"], "").strip()
        if key:
            return p, key

    log("❌ No API key found! Set at least one of the following in your .env file:")
    for p in PROVIDERS:
        log(f"   • {p['env_key']}")
    log("")
    log("   Get free keys at:")
    log("     OpenRouter : https://openrouter.ai/")
    log("     Gemini     : https://aistudio.google.com/apikey")
    sys.exit(1)


def extract_video_id(raw: str) -> str:
    """
    Accept a full YouTube URL *or* a plain video ID and return just the 11-char ID.
    Supports formats like:
      - https://www.youtube.com/watch?v=VIDEO_ID
      - https://youtu.be/VIDEO_ID
      - https://www.youtube.com/embed/VIDEO_ID
      - VIDEO_ID (plain)
    """
    patterns = [
        r"(?:youtube\.com/watch\?.*v=)([\w-]{11})",
        r"(?:youtu\.be/)([\w-]{11})",
        r"(?:youtube\.com/embed/)([\w-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, raw)
        if match:
            return match.group(1)
    if re.match(r"^[\w-]{11}$", raw):
        return raw
    return raw  # let the API validate it


def fetch_transcript(video_id: str, languages: list[str]) -> str:
    """Fetch the transcript for *video_id* and return it as plain text."""
    api = YouTubeTranscriptApi()
    try:
        raw = api.fetch(video_id=video_id, languages=languages).to_raw_data()
    except Exception as exc:
        error_name = type(exc).__name__
        if "TranscriptsDisabled" in error_name:
            log(f"❌ Transcripts are disabled for video: {video_id}")
        elif "NoTranscriptFound" in error_name:
            log(f"❌ No transcript found for video '{video_id}' in languages: {languages}")
            log("   Try specifying different languages with the -l flag (e.g. -l en,es)")
        elif "VideoUnavailable" in error_name:
            log(f"❌ Video '{video_id}' is unavailable or does not exist.")
        else:
            log(f"❌ Failed to fetch transcript: {exc}")
        sys.exit(1)

    lines = []
    for segment in raw:
        text = segment.get("text", "").strip()
        if text:
            lines.append(text)
    transcript_text = " ".join(lines)

    if not transcript_text.strip():
        log("❌ Transcript fetched but contains no text.")
        sys.exit(1)

    return transcript_text


# ---------------------------------------------------------------------------
# Chunking for large transcripts
# ---------------------------------------------------------------------------
def chunk_text(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> list[str]:
    """
    Split *text* into chunks of at most *max_chars* characters, breaking on
    sentence boundaries where possible so the LLM gets coherent input.
    """
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    while text:
        if len(text) <= max_chars:
            chunks.append(text)
            break

        window = text[:max_chars]
        break_at = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
        if break_at == -1 or break_at < max_chars // 2:
            break_at = window.rfind(" ")
        if break_at == -1:
            break_at = max_chars

        chunks.append(text[: break_at + 1].strip())
        text = text[break_at + 1 :].strip()

    return chunks


# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------
SUMMARY_PROMPT = textwrap.dedent("""\
    You are an expert content analyst. Given the transcript of a YouTube video, \
    produce a **comprehensive yet concise summary** following this structure:

    ## 🎬 Overview
    A 2-3 sentence high-level description of what the video is about.

    ## 🔑 Key Points
    - Bullet-point list of the most important ideas, arguments, or facts presented.

    ## 📝 Detailed Breakdown
    A short paragraph (or numbered sections) walking through the video's content \
    in chronological order, capturing important details, examples, and conclusions.

    ## 💡 Key Takeaways
    - The top 3-5 actionable insights or conclusions a viewer should remember.

    ---
    Rules:
    - Be factual — only include information present in the transcript.
    - Ignore filler words, sponsor segments, and repetitive content.
    - Use clear, professional language.
""")

MERGE_PROMPT = textwrap.dedent("""\
    You are an expert content analyst. You have been given **partial summaries** \
    of consecutive chunks of a single YouTube video transcript. Your task is to \
    merge them into **one unified, coherent summary** following this structure:

    ## 🎬 Overview
    A 2-3 sentence high-level description of what the video is about.

    ## 🔑 Key Points
    - Bullet-point list of the most important ideas, arguments, or facts presented.

    ## 📝 Detailed Breakdown
    A short paragraph (or numbered sections) walking through the video's content \
    in chronological order, capturing important details, examples, and conclusions.

    ## 💡 Key Takeaways
    - The top 3-5 actionable insights or conclusions a viewer should remember.

    ---
    Rules:
    - Eliminate redundancy across chunks.
    - Be factual — only include information present in the partial summaries.
    - Use clear, professional language.
""")


def call_llm(provider: dict, api_key: str, prompt: str) -> str | None:
    """Send *prompt* to the configured provider and return the reply."""
    url, headers, payload = provider["builder"](api_key, provider["model"], prompt)

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        log(f"❌ Request to {provider['name']} timed out. Try again later.")
        return None
    except requests.exceptions.ConnectionError:
        log(f"❌ Could not connect to {provider['name']}. Check your internet connection.")
        return None
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        if status == 401:
            log(f"❌ Authentication failed. Your {provider['env_key']} may be invalid.")
        elif status == 429:
            log(f"❌ Rate limit exceeded on {provider['name']}. Wait a moment and try again.")
        elif status == 503:
            log(f"❌ {provider['name']} is temporarily unavailable. Try again later.")
        else:
            log(f"❌ {provider['name']} returned HTTP {status}: {exc}")
        return None
    except requests.exceptions.RequestException as exc:
        log(f"❌ Network error: {exc}")
        return None

    try:
        data = response.json()
    except ValueError:
        log(f"❌ {provider['name']} returned invalid JSON.")
        return None

    content, error = provider["extractor"](data)
    if error:
        log(f"❌ {provider['name']}: {error}")
        return None
    return content


def generate_summary(provider: dict, api_key: str, transcript: str) -> str | None:
    """
    Generate a summary for the given *transcript* using *provider*.
    Chunks large transcripts and merges partial summaries automatically.
    """
    chunks = chunk_text(transcript)
    total = len(chunks)

    if total == 1:
        log("📄 Transcript fits in a single request.")
        prompt = f"{SUMMARY_PROMPT}\n\nTranscript:\n{chunks[0]}"
        log(f"🚀 Generating summary via {provider['name']} ({provider['model']})…")
        return call_llm(provider, api_key, prompt)

    # --- Multi-chunk path ---
    log(f"📄 Transcript is large — split into {total} chunks for processing.")
    partial_summaries: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        log(f"🚀 Summarising chunk {idx}/{total} via {provider['name']}…")
        prompt = (
            f"{SUMMARY_PROMPT}\n\n"
            f"[This is part {idx} of {total} of the full transcript.]\n\n"
            f"Transcript (part {idx}):\n{chunk}"
        )
        result = call_llm(provider, api_key, prompt)
        if result is None:
            log(f"⚠️  Failed on chunk {idx}. Aborting.")
            return None
        partial_summaries.append(f"--- Chunk {idx}/{total} Summary ---\n{result}")

    log("🔗 Merging partial summaries into a final summary…")
    merged_input = "\n\n".join(partial_summaries)

    if len(merged_input) > MAX_CHARS_PER_CHUNK:
        log("⚠️  Merged summaries are very large — truncating to fit model limits.")
        merged_input = merged_input[:MAX_CHARS_PER_CHUNK]

    merge_prompt = f"{MERGE_PROMPT}\n\nPartial Summaries:\n{merged_input}"
    return call_llm(provider, api_key, merge_prompt)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
def main() -> None:
    provider_names = ", ".join(p["name"] for p in PROVIDERS)

    parser = ArgumentParser(
        description="Generate a concise summary of any YouTube video from its transcript.",
        epilog=(
            "Examples:\n"
            "  python main.py -v dQw4w9WgXcQ\n"
            "  python main.py -v 'https://youtu.be/dQw4w9WgXcQ' -m gemini\n"
            "  python main.py -v dQw4w9WgXcQ -l en,es -m openai\n"
        ),
    )
    parser.add_argument(
        "-v", "--video",
        required=True,
        help="YouTube video ID or full URL",
    )
    parser.add_argument(
        "-l", "--languages",
        default="en,hi",
        help="Comma-separated language codes for the transcript (default: en,hi)",
    )
    parser.add_argument(
        "-m", "--model",
        default=None,
        help=(
            f"Force a specific provider instead of auto-detecting. "
            f"Choices: {provider_names}"
        ),
    )

    args = parser.parse_args()

    # Resolve provider
    provider, api_key = detect_provider(args.model)

    video_id = extract_video_id(args.video)
    languages = [lang.strip() for lang in args.languages.split(",") if lang.strip()]

    if not languages:
        log("❌ No valid languages provided. Using default: en, hi")
        languages = ["en", "hi"]

    log(f"🎥 Video ID : {video_id}")
    log(f"🌐 Languages: {', '.join(languages)}")
    log(f"🤖 Provider : {provider['name']} ({provider['model']})")
    log("")

    # 1. Fetch transcript
    log("📥 Fetching transcript…")
    transcript = fetch_transcript(video_id, languages)
    log(f"✅ Transcript fetched ({len(transcript):,} characters).")
    log("")

    # 2. Generate summary
    summary = generate_summary(provider, api_key, transcript)
    if summary is None:
        log("")
        log("❌ Could not generate a summary. See errors above.")
        sys.exit(1)

    # 3. Output
    log("")
    log("✅ Summary generated successfully!")
    log("=" * 60)
    print(summary)


if __name__ == "__main__":
    main()
