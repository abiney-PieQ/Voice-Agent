import asyncio
import io
import logging
import re
import struct
import wave
from typing import Optional

from app.core.config import get_settings
from app.services.openai.client import get_openai_client

logger = logging.getLogger(__name__)
settings = get_settings()

# ─── TTS Text Sanitiser ───────────────────────────────────────────────────────
# Strips formatting characters that should never be spoken aloud.
# Converts currency symbols to spoken equivalents.
# Removes emoji, markdown, bullet points, JSON artifacts, and code blocks.

# Phase 0: Convert "Item - ₹NNN" or "Item – ₹NNN" to "Item for NNN rupees"
# This handles the common menu item price pattern before generic currency substitution.
_DASH_PRICE_RE = re.compile(
    r"([A-Za-z][^₹\n]*?)\s*[-–—]\s*₹\s*([\d,]+(?:\.\d{1,2})?)"
)

# Mapping of currency / special symbols to their spoken form
_CURRENCY_MAP = [
    (re.compile(r"₹\s*([\d,]+(?:\.\d{1,2})?)"), r"\1 rupees"),   # ₹299 → 299 rupees
    (re.compile(r"Rs\.?\s*([\d,]+(?:\.\d{1,2})?)", re.I), r"\1 rupees"),
    (re.compile(r"\$\s*([\d,]+(?:\.\d{1,2})?)"), r"\1 dollars"),
    (re.compile(r"€\s*([\d,]+(?:\.\d{1,2})?)"), r"\1 euros"),
]

# Common abbreviation / shorthand expansions for natural speech
_ABBREV_MAP = [
    (re.compile(r"\bqty\b", re.I), "quantity"),
    (re.compile(r"\bpls\b", re.I), "please"),
    (re.compile(r"\bw/\b"), "with"),
    (re.compile(r"\bw/o\b"), "without"),
    (re.compile(r"\bveg\b", re.I), "vegetarian"),
    (re.compile(r"\bno\.\s*(\d+)", re.I), r"number \1"),
    (re.compile(r"\bapprox\b", re.I), "approximately"),
    (re.compile(r"\bmin\b", re.I), "minutes"),
    (re.compile(r"\bthanks\b", re.I), "thank you"),
]

# Patterns stripped entirely (order matters)
_STRIP_PATTERNS = [
    re.compile(r"```[\s\S]*?```"),           # code blocks
    re.compile(r"`[^`]+`"),                  # inline code
    re.compile(r"^#{1,6}\s+", re.M),        # markdown headings
    re.compile(r"\*{1,3}([^*]+)\*{1,3}"),   # bold / italic → keep text
    re.compile(r"_{1,2}([^_]+)_{1,2}"),     # underscore emphasis → keep text
    re.compile(r"\[([^\]]+)\]\([^)]+\)"),   # markdown links → keep label
    re.compile(r"^[\-\*\+•\u2022\u2023\u25E6]\s+", re.M),  # bullet symbols
    re.compile(r"^\d+[.):]\s+", re.M),      # numbered list prefixes
    re.compile(r"^>+\s*", re.M),            # blockquotes
    re.compile(r"~~([^~]+)~~"),              # strikethrough → keep text
    re.compile(r"---+|===+"),               # horizontal rules
    re.compile(r"\{[^{}]+\}"),              # JSON fragments / template vars
    re.compile(r"<[^>]+>"),                 # HTML / XML tags
]

# Emoji: strip via broad Unicode ranges
_EMOJI_RE = re.compile(
    "[\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\u200d\ufe0f]+",
    flags=re.UNICODE,
)

# Repeated punctuation that causes unnatural pauses (e.g. "!!!" → "!")
_REPEAT_PUNCT_RE = re.compile(r"([!?.]){2,}")

# Ellipsis to natural pause word
_ELLIPSIS_RE = re.compile(r"\.{2,}|\u2026")


def sanitize_for_tts(text: str) -> str:
    """
    Convert LLM output into clean, natural speech text.

    Pipeline:
      0. Convert "Item - ₹NNN" → "Item for NNN rupees" (natural menu price reading)
      1. Apply currency substitutions (₹, $, €, Rs.)
      2. Expand common abbreviations (qty, pls, w/, etc.)
      3. Strip markdown / JSON / HTML formatting
      4. Strip emoji
      5. Convert ellipsis → natural pause phrasing
      6. Collapse repeated punctuation
      7. Collapse whitespace

    Returns clean text ready for OpenAI TTS synthesis.
    """
    # 0. Convert dash-price pattern: "Chicken Biryani - ₹299" → "Chicken Biryani for 299 rupees"
    text = _DASH_PRICE_RE.sub(lambda m: f"{m.group(1).strip()} for {m.group(2)} rupees", text)

    # 1. Apply currency substitutions first (before stripping symbols)
    for pattern, replacement in _CURRENCY_MAP:
        text = pattern.sub(replacement, text)

    # 2. Expand abbreviations for natural speech
    for pattern, replacement in _ABBREV_MAP:
        text = pattern.sub(replacement, text)

    # 3. Apply strip patterns (some keep inner text via group(1))
    for pattern in _STRIP_PATTERNS:
        # Patterns with a capture group keep the inner text
        if pattern.groups:
            text = pattern.sub(lambda m: m.group(1), text)
        else:
            text = pattern.sub(" ", text)

    # 4. Strip emoji
    text = _EMOJI_RE.sub("", text)

    # 5. Convert ellipsis to a natural pause (comma + space)
    text = _ELLIPSIS_RE.sub(", ", text)

    # 6. Collapse repeated punctuation (e.g. "!!!" → "!")
    text = _REPEAT_PUNCT_RE.sub(r"\1", text)

    # 7. Collapse multiple spaces / newlines into a single space
    text = re.sub(r"\s+", " ", text).strip()

    return text


async def synthesize_speech(
    text: str,
    voice: Optional[str] = None,
    speed: float = 1.0,
) -> bytes:
    """
    Convert text to speech using OpenAI gpt-4o-mini-tts (non-blocking).

    Voice: nova — warm, expressive, natural-sounding voice.
    Speed: unused (OpenAI TTS does not expose a speed parameter; kept for
           API compatibility with the existing /voice/synthesize endpoint).

    Text is sanitised before synthesis to strip markdown, emoji, currency
    symbols (replaced with spoken equivalents), and other formatting that
    should never be spoken aloud.

    Returns WAV audio bytes, or a short silence on failure.
    """
    clean_text = sanitize_for_tts(text)
    if not clean_text.strip():
        return _generate_silence()

    selected_voice = voice or settings.openai_tts_voice
    model = settings.openai_tts_model

    logger.debug(
        "TTS synthesis | model=%s voice=%s | text=%r",
        model, selected_voice, clean_text[:80],
    )

    try:
        client = get_openai_client()
        response = await client.audio.speech.create(
            model=model,
            voice=selected_voice,
            input=clean_text,
            response_format="wav",
            speed=speed,
        )
        # response.content holds the full WAV bytes
        return response.content
    except Exception as e:
        logger.error("OpenAI TTS error: %s", e)
        return _generate_silence()


def _generate_silence(duration_seconds: float = 0.5, sample_rate: int = 24000) -> bytes:
    """Generate a short silence WAV as a fallback (uses stdlib only)."""
    num_frames = int(duration_seconds * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)           # 16-bit PCM
        w.setframerate(sample_rate)
        w.writeframes(b"\x00\x00" * num_frames)
    buf.seek(0)
    return buf.read()
