"""
viz_analyzer.py — read a scientific data visualization and explain it in plain language.

Core, UI-free engine. Takes an image (a photo of a chart/plot/diagram, or an
uploaded figure) and asks Claude's vision model to translate it into a layered,
jargon-free description: a one-line summary, what kind of visual it is, what it
measures, the key patterns, a plain-language takeaway, and honest caveats.

Used by:
  - viz_app.py  (Streamlit camera + upload UI)
  - viz_cli.py  (headless / scriptable path, also the test entry point)

Auth: uses the standard Anthropic credential chain (ANTHROPIC_API_KEY, or an
`ant auth login` profile). Nothing is hard-coded.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Iterator, Optional

import anthropic

# claude-opus-5 is strong at chart / document / diagram understanding. Override
# with VIZ_MODEL if you want a cheaper or different model.
import os

MODEL = os.environ.get("VIZ_MODEL", "claude-opus-5")

# Supported image media types (Anthropic vision accepts these).
SUPPORTED_MEDIA_TYPES = {
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
}

# How much prior-knowledge the explanation assumes. Maps a short key to an
# instruction the model folds into its system prompt.
AUDIENCES: dict[str, str] = {
    "kid": (
        "Explain as if to a curious 12-year-old. Use everyday words and simple "
        "comparisons. Never assume prior knowledge of statistics or the subject."
    ),
    "general": (
        "Explain for a general adult audience with no background in this field. "
        "Define any unavoidable technical term in the same sentence you use it."
    ),
    "student": (
        "Explain for a high-school or early-undergraduate student. You may use "
        "basic terms (mean, correlation, axis) but still define specialized jargon."
    ),
    "new_expert": (
        "Explain for someone technically literate but new to THIS subfield. You "
        "can assume comfort with charts and basic stats; focus on domain-specific "
        "meaning and what would and wouldn't be a valid takeaway."
    ),
}

DEFAULT_AUDIENCE = "general"

_SYSTEM_TEMPLATE = """\
You are a careful science communicator. Your job is to look at a single scientific \
data visualization — a chart, plot, graph, map, diagram, micrograph, gel, heatmap, \
or similar — and translate it into a clear, honest, plain-language description.

{audience}

Read the image closely before writing. Use tables, axes, labels, legends, units, \
error bars, and annotations as your evidence. Do not invent numbers or trends that \
you cannot actually see. If part of the image is blurry, cut off, or unreadable, \
say so plainly rather than guessing.

Respond in GitHub-flavored Markdown with exactly these sections, in this order:

## In one sentence
A single plain sentence: what this visualization is showing overall.

## What kind of visualization
Name the visual type in plain terms and say what each axis / color / dimension \
represents, including units where shown. If there's a legend, explain it.

## What it's measuring
The variables involved and what's being compared or related — in words, not jargon.

## What it shows
The 2–5 most important patterns, trends, or values a reader should take away. \
Reference concrete features you can see (e.g. "the orange line rises sharply after \
2010"). Be specific but readable.

## The takeaway
The bottom line in one short paragraph: what a non-expert should understand from \
this, and why it might matter.

## Read with care
Honest caveats: anything ambiguous, unreadable, or easy to misread; what the chart \
does NOT let you conclude; and any missing context (sample size, error bars, source) \
you'd want before trusting it.

{focus}
Keep it tight and readable. Prefer complete sentences over fragments. Do not add \
sections beyond the six above.
"""


@dataclass
class AnalysisRequest:
    """Everything needed to analyze one image."""

    image_bytes: bytes
    media_type: str
    audience: str = DEFAULT_AUDIENCE
    focus: Optional[str] = None  # optional user question, e.g. "what's the y-axis?"
    model: str = MODEL
    max_tokens: int = 4000

    def validate(self) -> None:
        if not self.image_bytes:
            raise ValueError("No image data provided.")
        if self.media_type not in SUPPORTED_MEDIA_TYPES:
            raise ValueError(
                f"Unsupported image type {self.media_type!r}. "
                f"Supported: {', '.join(sorted(SUPPORTED_MEDIA_TYPES))}."
            )
        if self.audience not in AUDIENCES:
            raise ValueError(
                f"Unknown audience {self.audience!r}. "
                f"Choose one of: {', '.join(AUDIENCES)}."
            )


@dataclass
class AnalysisResult:
    """The finished explanation plus a little metadata."""

    text: str
    model: str
    refused: bool = False
    refusal_reason: Optional[str] = None
    usage: dict = field(default_factory=dict)


def _build_system(audience: str, focus: Optional[str]) -> str:
    focus_block = ""
    if focus and focus.strip():
        focus_block = (
            "The reader also asked specifically: "
            f"\"{focus.strip()}\". Answer that inside the most relevant section "
            "above (usually 'What it shows' or 'Read with care'), without adding "
            "a new heading.\n\n"
        )
    return _SYSTEM_TEMPLATE.format(audience=AUDIENCES[audience], focus=focus_block)


def _content_blocks(req: AnalysisRequest) -> list[dict]:
    b64 = base64.standard_b64encode(req.image_bytes).decode("utf-8")
    return [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": req.media_type,
                "data": b64,
            },
        },
        {
            "type": "text",
            "text": "Explain this scientific visualization following your instructions.",
        },
    ]


def analyze(req: AnalysisRequest, client: Optional[anthropic.Anthropic] = None) -> AnalysisResult:
    """Analyze one image and return the full explanation (non-streaming)."""
    req.validate()
    client = client or anthropic.Anthropic()

    with client.messages.stream(
        model=req.model,
        max_tokens=req.max_tokens,
        output_config={"effort": "high"},
        system=_build_system(req.audience, req.focus),
        messages=[{"role": "user", "content": _content_blocks(req)}],
    ) as stream:
        message = stream.get_final_message()

    if message.stop_reason == "refusal":
        reason = None
        if getattr(message, "stop_details", None):
            reason = getattr(message.stop_details, "category", None)
        return AnalysisResult(
            text="",
            model=message.model,
            refused=True,
            refusal_reason=reason,
        )

    text = "".join(b.text for b in message.content if b.type == "text")
    usage = {
        "input_tokens": message.usage.input_tokens,
        "output_tokens": message.usage.output_tokens,
    }
    return AnalysisResult(text=text, model=message.model, usage=usage)


def analyze_stream(
    req: AnalysisRequest, client: Optional[anthropic.Anthropic] = None
) -> Iterator[str]:
    """Yield the explanation incrementally, for a responsive UI.

    Yields text chunks as they arrive. If the request is refused, yields a single
    human-readable notice instead.
    """
    req.validate()
    client = client or anthropic.Anthropic()

    with client.messages.stream(
        model=req.model,
        max_tokens=req.max_tokens,
        output_config={"effort": "high"},
        system=_build_system(req.audience, req.focus),
        messages=[{"role": "user", "content": _content_blocks(req)}],
    ) as stream:
        got_text = False
        for text in stream.text_stream:
            got_text = True
            yield text
        message = stream.get_final_message()

    if message.stop_reason == "refusal" and not got_text:
        yield (
            "\n\n_The model declined to analyze this image. "
            "Try a clearer photo of the chart, or a different image._"
        )


def fetch_image_url(url: str, timeout: float = 20.0, max_bytes: int = 8_000_000) -> tuple[bytes, str]:
    """Download an image from a URL and return (bytes, media_type).

    Validates the response is a supported image type and within a size cap.
    Used by the app's built-in examples, which reference images by URL rather
    than bundling third-party figures into the repo.
    """
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "Scope/1.0 (viz-explainer)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 — fixed https URLs
        media_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        data = resp.read(max_bytes + 1)

    if len(data) > max_bytes:
        raise ValueError(f"Image is larger than the {max_bytes // 1_000_000} MB limit.")
    if media_type not in SUPPORTED_MEDIA_TYPES:
        # Fall back to extension sniffing when the server sends a generic type.
        media_type = guess_media_type(url, fallback=media_type or "image/png")
    if media_type not in SUPPORTED_MEDIA_TYPES:
        raise ValueError(f"URL did not return a supported image type (got {media_type!r}).")
    return data, media_type


def guess_media_type(filename: str, fallback: str = "image/png") -> str:
    """Best-effort media type from a filename extension."""
    lower = filename.lower()
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".gif"):
        return "image/gif"
    if lower.endswith(".webp"):
        return "image/webp"
    return fallback
