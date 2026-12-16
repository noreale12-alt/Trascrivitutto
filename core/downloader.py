"""Scarica file da link: Google Drive (file e cartelle), Dropbox, YouTube e 1000+ siti, link diretti."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlparse

import requests

MEDIA_EXT = {
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac", ".wma", ".amr", ".aiff",
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".wmv", ".flv", ".m4v", ".3gp", ".mpeg", ".mpg", ".ts",
}

Progress = Callable[[float, str], None]


def _noop(_f: float, _m: str) -> None:
    pass


def is_gdrive(url: str) -> bool:
    return "drive.google.com" in url or "docs.google.com" in url


def _gdrive(url: str, dest: Path, progress: Progress) -> list[Path]:
    import gdown

    progress(0.1, "Download da Google Drive…")
    if "/folders/" in url:
        files = gdown.download_folder(url=url, output=str(dest), quiet=True, remaining_ok=True)
        paths = [Path(f) for f in (files or []) if Path(f).suffix.lower() in MEDIA_EXT]
        if not paths:
            raise RuntimeError("Nessun file audio/video trovato nella cartella Drive.")
        return paths
    out = gdown.download(url=url, output=str(dest) + "/", quiet=True, fuzzy=True)
    if not out:
        raise RuntimeError(
            "Download da Drive non riuscito. Verifica che il file sia condiviso come "
            "'Chiunque abbia il link'."
        )
    return [Path(out)]


def _normalize(url: str) -> str:
    if "dropbox.com" in url:
        url = re.sub(r"([?&])dl=0", r"\1dl=1", url)
        if "dl=1" not in url:
            url += ("&" if "?" in url else "?") + "dl=1"
    return url


def _filename_from_response(resp: requests.Response, url: str) -> str:
    cd = resp.headers.get("content-disposition", "")
    m = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)", cd)
    name = unquote(m.group(1)) if m else unquote(Path(urlparse(url).path).name)
    name = re.sub(r"[^\w.\- ]", "_", name).strip() or "file_scaricato"
    if not Path(name).suffix:
        ctype = resp.headers.get("content-type", "")
        name += ".mp4" if "video" in ctype else ".mp3"
    return name


def _direct(url: str, dest: Path, progress: Progress) -> list[Path]:
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if "text/html" in ctype:
            raise RuntimeError("Il link non punta a un file audio/video scaricabile.")
        path = dest / _filename_from_response(r, url)
        total = int(r.headers.get("content-length") or 0)
        done = 0
        with open(path, "wb") as fh:
            for block in r.iter_content(chunk_size=1024 * 1024):
                fh.write(block)
                done += len(block)
                if total:
                    progress(done / total, f"Download {done / 1e6:.0f}/{total / 1e6:.0f} MB")
    return [path]


def _ytdlp(url: str, dest: Path, progress: Progress) -> list[Path]:
    import yt_dlp

    def hook(d):
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                progress(d.get("downloaded_bytes", 0) / total, "Download dal sito…")

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(dest / "%(title).80s [%(id)s].%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "progress_hooks": [hook],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        entries = info.get("entries") or [info]
        paths = []
        for e in entries:
            if not e:
                continue
            reqs = e.get("requested_downloads") or []
            p = Path(reqs[0]["filepath"]) if reqs and reqs[0].get("filepath") else Path(ydl.prepare_filename(e))
            if p.exists():
                paths.append(p)
    if not paths:
        raise RuntimeError("Nessun file scaricato.")
    return paths


def fetch(url: str, dest: Path, progress: Progress = _noop) -> list[Path]:
    """Scarica il contenuto del link e restituisce i percorsi locali."""
    url = url.strip()
    dest.mkdir(parents=True, exist_ok=True)
    if is_gdrive(url):
        return _gdrive(url, dest, progress)

    url = _normalize(url)
    if Path(urlparse(url).path).suffix.lower() in MEDIA_EXT or "dropbox.com" in url:
        return _direct(url, dest, progress)

    try:
        return _ytdlp(url, dest, progress)
    except Exception as yt_err:
        try:
            return _direct(url, dest, progress)
        except Exception:
            raise RuntimeError(f"Impossibile scaricare il link: {yt_err}") from yt_err
