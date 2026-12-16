"""Flusso completo: compressione -> suddivisione -> trascrizione -> unione."""
from __future__ import annotations

import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .audio import choose_quality, compress_audio, probe_duration, split_audio
from .transcriber import Segment, clean_segments, get_engine


@dataclass
class JobOptions:
    engine: str = "local"
    api_key: str = ""
    model: str = ""
    language: str | None = None  # None = rilevamento automatico
    quality: str = "auto"  # auto | alta | media | bassa | minima
    chunk_minutes: float = 10
    parallel: int = 3  # parti inviate insieme ai motori cloud


@dataclass
class TranscriptResult:
    title: str
    source: str
    duration: float
    language: str | None
    quality: str
    chunks: int
    segments: list[Segment] = field(default_factory=list)
    # paragrafi corretti dalla rifinitura AI: [(inizio, testo), ...]
    refined: list[tuple[float, str]] | None = None

    @property
    def text(self) -> str:
        if self.refined:
            return "\n\n".join(t for _s, t in self.refined)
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

        n = len(chunks)
        results: list[tuple[list[Segment], str | None] | None] = [None] * n
        # I motori cloud elaborano più parti in parallelo (molto più veloce);
        # quello locale una alla volta, per non esaurire la memoria.
        workers = min(opts.parallel, n) if engine.limits.max_mb else 1
        progress(0.15, f"Trascrizione di {n} parti…")
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(engine.transcribe, c, opts.language): i
                           for i, (c, _off) in enumerate(chunks)}
                done = 0
                for fut in as_completed(futures):
                    results[futures[fut]] = fut.result()
                    done += 1
                    progress(0.15 + 0.83 * done / n, f"Trascritte {done} parti su {n}…")
        else:
            for i, (chunk, _off) in enumerate(chunks):
                progress(0.15 + 0.83 * i / n, f"Trascrizione parte {i + 1} di {n}…")
                results[i] = engine.transcribe(chunk, opts.language)

        all_segments: list[Segment] = []
        language = opts.language
        for (segs, lang), (_c, offset) in zip(results, chunks):
            language = language or lang
            for s in segs:
                all_segments.append(Segment(s.start + offset, s.end + offset, s.text))

        all_segments = clean_segments(all_segments)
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
