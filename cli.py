"""Uso da riga di comando.

Esempi:
  python cli.py lezione.mp4
  python cli.py "https://drive.google.com/file/d/XXXX/view" -f txt docx pdf
  python cli.py podcast.mp3 --engine groq --lang it --quality bassa
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from core.downloader import fetch
from core.exporters import FORMATS, export_all
from core.pipeline import JobOptions, transcribe_file
from core.transcriber import ENGINES


def main() -> None:
    ap = argparse.ArgumentParser(description="TrascriviTutto da riga di comando")
    ap.add_argument("sorgenti", nargs="+", help="file locali o link (Drive, YouTube, URL…)")
    ap.add_argument("--engine", choices=list(ENGINES), default="local")
    ap.add_argument("--model", default="", help="es. small, medium, large-v3-turbo")
    ap.add_argument("--lang", default=None, help="codice lingua, es. it (vuoto = automatico)")
    ap.add_argument("--quality", default="auto", choices=["auto", "alta", "media", "bassa", "minima"])
    ap.add_argument("--chunk", type=float, default=10, help="minuti per parte")
    ap.add_argument("-f", "--formats", nargs="+", default=["txt"], choices=list(FORMATS))
    ap.add_argument("--timestamps", action="store_true")
    ap.add_argument("-o", "--out", default="trascrizioni")
    a = ap.parse_args()

    key = os.environ.get("GROQ_API_KEY" if a.engine == "groq" else "OPENAI_API_KEY", "")
    opts = JobOptions(engine=a.engine, api_key=key, model=a.model, language=a.lang,
                      quality=a.quality, chunk_minutes=a.chunk)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())

    def show(f: float, m: str) -> None:
        print(f"\r[{f * 100:5.1f}%] {m:<60}", end="", flush=True)

    try:
        for i, src in enumerate(a.sorgenti):
            paths = [Path(src)] if Path(src).exists() else fetch(src, tmp / str(i), show)
            for p in paths:
                print(f"\n▶ {p.name}")
                res = transcribe_file(p, opts, show)
                for name, data in export_all(res, a.formats, a.timestamps).items():
                    (out / name).write_bytes(data)
                    print(f"\n  salvato: {out / name}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
