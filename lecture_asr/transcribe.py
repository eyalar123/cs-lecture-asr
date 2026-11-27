"""Speech-to-text with faster-whisper, with optional glossary biasing.

Modes (the experiment conditions in docs/04-detailed-design.md):
    baseline   - model as is
    prompt     - glossary passed as Whisper initial_prompt
    correct    - baseline output + glossary post-correction
    prompt+correct
"""

from dataclasses import asdict, dataclass
from pathlib import Path

from .glossary import Glossary

SUPPORTED_AUDIO = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
MODES = ("baseline", "prompt", "correct", "prompt+correct")


@dataclass
class Segment:
    start: float
    end: float
    text: str


class TranscriptionError(RuntimeError):
    """Raised for controlled, user-facing failures."""


def transcribe(
    audio_path: str | Path,
    model_name: str = "large-v3",
    mode: str = "baseline",
    glossary: Glossary | None = None,
    device: str = "auto",
) -> list[Segment]:
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise TranscriptionError(f"Audio file not found: {audio_path}")
    if audio_path.suffix.lower() not in SUPPORTED_AUDIO:
        raise TranscriptionError(
            f"Unsupported audio format '{audio_path.suffix}'. Use one of {sorted(SUPPORTED_AUDIO)}"
        )
    if mode not in MODES:
        raise TranscriptionError(f"Unknown mode '{mode}'. Use one of {MODES}")
    if mode != "baseline" and glossary is None:
        raise TranscriptionError(f"Mode '{mode}' needs --glossary")

    try:
        from faster_whisper import WhisperModel  # imported lazily: heavy dependency
    except ImportError as e:
        raise TranscriptionError(
            "faster-whisper is not installed. Run: pip install -r requirements-asr.txt"
        ) from e

    model = WhisperModel(model_name, device=device, compute_type="auto")
    use_prompt = "prompt" in mode
    # initial_prompt only conditions the first 30-second window; hotwords are
    # added to every window, so long lectures keep the bias (see docs/02).
    prompt = glossary.prompt() if use_prompt else None
    hotwords = ", ".join(glossary.terms) if use_prompt else None
    raw_segments, _info = model.transcribe(
        str(audio_path),
        language="he",         # ivrit.ai model card: language detection is degraded, force Hebrew
        initial_prompt=prompt,
        hotwords=hotwords,
        vad_filter=True,       # skip silence; long lectures have many pauses
        beam_size=5,
        temperature=0.0,       # deterministic decoding for repeatable runs
    )

    segments = []
    for s in raw_segments:
        text = s.text.strip()
        if "correct" in mode:
            text = glossary.correct(text)
        segments.append(Segment(round(s.start, 2), round(s.end, 2), text))
    return segments


def to_dicts(segments: list[Segment]) -> list[dict]:
    return [asdict(s) for s in segments]


def plain_text(segments: list[Segment]) -> str:
    return "\n".join(s.text for s in segments)
