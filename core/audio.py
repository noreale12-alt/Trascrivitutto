"""Gestione audio con ffmpeg: durata, compressione, riduzione qualità e suddivisione."""
from __future__ import annotations

import csv
import re
import shutil
import subprocess
from pathlib import Path

# qualità -> (frequenza di campionamento, bitrate)
QUALITY_PRESETS = {
    "alta": ("16000", "64k"),
    "media": ("16000", "32k"),
    "bassa": ("16000", "24k"),
    "minima": ("12000", "16k"),
}

# codec in ordine di preferenza: (encoder, estensione, argomenti extra)
CODECS = [
    ("libopus", ".ogg", ["-application", "voip"]),
    ("libmp3lame", ".mp3", []),
    ("aac", ".m4a", []),
]


def ffmpeg_bin() -> str:
    """Trova ffmpeg nel sistema o, in mancanza, quello del pacchetto imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "ffmpeg non trovato. Installalo (vedi README) oppure esegui: pip install imageio-ffmpeg"
        ) from exc


def ffmpeg_available() -> bool:
    try:
        ffmpeg_bin()
        return True
    except RuntimeError:
        return False


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace")


def probe_duration(path: Path) -> float:
    """Durata in secondi (0 se non determinabile)."""
    res = _run([ffmpeg_bin(), "-hide_banner", "-i", str(path)])
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr)
    if not m:
        return 0.0
    h, mnt, s = m.groups()
    return int(h) * 3600 + int(mnt) * 60 + float(s)


def has_audio(path: Path) -> bool:
    res = _run([ffmpeg_bin(), "-hide_banner", "-i", str(path)])
    return "Audio:" in res.stderr


def choose_quality(requested: str, duration: float) -> str:
    """Con 'auto' la qualità si abbassa da sola per i file molto lunghi."""
    if requested != "auto":
        return requested
    if duration > 4 * 3600:
        return "minima"
    if duration > 2 * 3600:
        return "bassa"
    return "media"


def compress_audio(src: Path, out_dir: Path, quality: str = "media") -> Path:
    """Estrae solo l'audio, mono, a bassa frequenza e bitrate: file molto più leggero."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not has_audio(src):
        raise RuntimeError(f"Il file '{src.name}' non contiene una traccia audio.")
    sr, br = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["media"])
    last_err = ""
    for codec, ext, extra in CODECS:
        dst = out_dir / f"audio_{quality}{ext}"
        cmd = [
            ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src), "-vn", "-sn", "-dn",
            "-ac", "1", "-ar", sr, "-c:a", codec, "-b:a", br, *extra, str(dst),
        ]
        res = _run(cmd)
        if res.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return dst
        last_err = res.stderr[-500:]
    raise RuntimeError(f"Compressione audio non riuscita: {last_err}")


def split_audio(
    src: Path,
    out_dir: Path,
    max_seconds: float = 600,
    max_mb: float | None = None,
) -> list[tuple[Path, float]]:
    """Divide l'audio in pezzi. Restituisce [(percorso, inizio_in_secondi), ...]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(src)
    size_mb = src.stat().st_size / (1024 * 1024)

    seg_time = max_seconds
    if max_mb and duration > 0 and size_mb > 0:
        # durata che sta sotto il limite di peso, con margine del 15%
        by_size = duration * (max_mb / size_mb) * 0.85
        seg_time = min(seg_time, by_size)
    seg_time = max(30.0, seg_time)

    if duration and duration <= seg_time and (not max_mb or size_mb <= max_mb):
        return [(src, 0.0)]

    ext = src.suffix
    pattern = out_dir / f"pezzo_%04d{ext}"
    list_file = out_dir / "pezzi.csv"
    cmd = [
        ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src), "-f", "segment", "-segment_time", f"{seg_time:.2f}",
        "-segment_list", str(list_file), "-segment_list_type", "csv",
        "-reset_timestamps", "1", "-c", "copy", str(pattern),
    ]
    res = _run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"Suddivisione non riuscita: {res.stderr[-500:]}")

    chunks: list[tuple[Path, float]] = []
    with open(list_file, newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if not row:
                continue
            chunks.append((out_dir / row[0], float(row[1])))

    # Sicurezza: se un pezzo supera ancora il limite, abbassa la qualità di quel pezzo
    if max_mb:
        fixed = []
        for path, start in chunks:
            if path.stat().st_size / (1024 * 1024) > max_mb:
                path = compress_audio(path, out_dir / f"ridotto_{path.stem}", "minima")
            fixed.append((path, start))
        chunks = fixed
    return chunks
