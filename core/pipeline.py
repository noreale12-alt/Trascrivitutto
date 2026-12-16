"""Flusso completo: compressione -> suddivisione -> trascrizione -> unione."""
from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .audio import choose_quality, compress_audio, probe_duration, split_audio
from .transcriber import Segment, get_engine


@dataclass
class JobOptions:
    engine: str = "local"
    api_key: str = ""
    model: str = ""
    language: str | None = None  # None = rilevamento automatico
    quality: str = "auto"  # auto | alta | media | bassa | minima
    chunk_minutes: float = 10


@dataclass
class TranscriptResult:
    title: str
    source: str
    duration: float
    language: str | None
    quality: str
    chunks: int
    segments: list[Segment] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments).strip()


Progress = Callable[[float, str], None]


def transcribe_file(path: Path, opts: JobOptions, progress: Progress | None = None,
                    title: str | None = None) -> TranscriptResult:
    progress = progress or (lambda f, m: None)
    work = Path(tempfile.mkdtemp(prefix="trascrivi_"))
    try:
        progress(0.02, "Analisi del file…")
        duration = probe_duration(path)
        quality = choose_quality(opts.quality, duration)

        progress(0.05, f"Compressione audio (qualità {quality})…")
        compressed = compress_audio(path, work / "audio", quality)
        if not duration:
            duration = probe_duration(compressed)

        engine = get_engine(opts.engine, opts.api_key, opts.model)
        max_sec = min(engine.limits.max_seconds, opts.chunk_minutes * 60)
        progress(0.12, "Suddivisione in parti…")
        chunks = split_audio(compressed, work / "chunks", max_seconds=max_sec, max_mb=engine.limits.max_mb)

        all_segments: list[Segment] = []
        language = opts.language
        n = len(chunks)
        for i, (chunk, offset) in enumerate(chunks):
            progress(0.15 + 0.83 * i / n, f"Trascrizione parte {i + 1} di {n}…")
            segs, lang = engine.transcribe(chunk, opts.language)
            language = language or lang
            for s in segs:
                all_segments.append(Segment(s.start + offset, s.end + offset, s.text))

        progress(1.0, "Completato")
        return TranscriptResult(
            title=title or path.stem,
            source=path.name,
            duration=duration,
            language=language,
            quality=quality,
            chunks=n,
            segments=all_segments,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
