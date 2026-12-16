"""Motori di trascrizione: Whisper locale (gratis, senza limiti), Groq e OpenAI."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import requests


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class EngineLimits:
    max_seconds: float  # durata massima di ogni pezzo
    max_mb: float | None  # peso massimo di ogni pezzo (None = nessun limite)


LOCAL_MODELS = ["tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"]

_model_cache: dict = {}


class LocalWhisper:
    """faster-whisper sul tuo computer/server: nessun limite di durata o di peso, nessun costo."""

    limits = EngineLimits(max_seconds=600, max_mb=None)

    def __init__(self, model: str = "small"):
        self.model_name = model or "small"

    def _model(self):
        if self.model_name not in _model_cache:
            from faster_whisper import WhisperModel

            _model_cache[self.model_name] = WhisperModel(
                self.model_name, device="auto", compute_type="int8"
            )
        return _model_cache[self.model_name]

    @staticmethod
    def _load_audio(path: Path):
        """Decodifica con ffmpeg in 16 kHz mono float32 (evita incompatibilità di PyAV)."""
        import subprocess

        import numpy as np

        from .audio import ffmpeg_bin

        res = subprocess.run(
            [ffmpeg_bin(), "-nostdin", "-loglevel", "error", "-i", str(path),
             "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
            capture_output=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Lettura audio non riuscita: {res.stderr.decode(errors='replace')[-300:]}")
        return np.frombuffer(res.stdout, np.int16).astype(np.float32) / 32768.0

    def transcribe(self, path: Path, language: str | None = None) -> tuple[list[Segment], str | None]:
        audio = self._load_audio(path)
        if audio.size == 0:
            return [], language
        segments, info = self._model().transcribe(
            audio, language=language, beam_size=5, vad_filter=True
        )
        out = [Segment(s.start, s.end, s.text.strip()) for s in segments if s.text.strip()]
        return out, getattr(info, "language", language)


class OpenAICompatible:
    """API compatibili con OpenAI (Groq, OpenAI). Ogni pezzo resta sotto i 25 MB."""

    limits = EngineLimits(max_seconds=600, max_mb=20)
    MIME = {".ogg": "audio/ogg", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".wav": "audio/wav"}

    def __init__(self, base_url: str, api_key: str, model: str):
        if not api_key:
            raise RuntimeError("Manca la chiave API per il motore cloud scelto.")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def transcribe(self, path: Path, language: str | None = None) -> tuple[list[Segment], str | None]:
        data = {"model": self.model, "response_format": "verbose_json", "temperature": "0"}
        if language:
            data["language"] = language
        mime = self.MIME.get(path.suffix.lower(), "application/octet-stream")

        resp = None
        for attempt in range(8):
            with open(path, "rb") as fh:
                resp = requests.post(
                    f"{self.base_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    data=data,
                    files={"file": (path.name, fh, mime)},
                    timeout=900,
                )
            if resp.status_code == 200:
                break
            if resp.status_code in (429, 500, 502, 503, 504):
                # limite di richieste raggiunto: aspetta e riprova
                wait = resp.headers.get("retry-after")
                try:
                    delay = float(wait) if wait else 5 * (2 ** attempt)
                except ValueError:
                    delay = 5 * (2 ** attempt)
                time.sleep(min(delay, 120))
                continue
            raise RuntimeError(f"Errore API {resp.status_code}: {resp.text[:300]}")
        else:
            raise RuntimeError("Il servizio è sovraccarico, riprova più tardi.")

        j = resp.json()
        segs = [
            Segment(float(s["start"]), float(s["end"]), s["text"].strip())
            for s in (j.get("segments") or [])
            if s.get("text", "").strip()
        ]
        if not segs and j.get("text"):
            segs = [Segment(0.0, float(j.get("duration") or 0), j["text"].strip())]
        return segs, j.get("language", language)


ENGINES = {
    "local": "Locale – Whisper (gratis, senza limiti)",
    "groq": "Groq – cloud velocissimo (chiave gratuita)",
    "openai": "OpenAI – cloud (a pagamento)",
}


def get_engine(engine: str, api_key: str = "", model: str = ""):
    if engine == "local":
        return LocalWhisper(model or "small")
    if engine == "groq":
        return OpenAICompatible("https://api.groq.com/openai/v1", api_key, model or "whisper-large-v3-turbo")
    if engine == "openai":
        return OpenAICompatible("https://api.openai.com/v1", api_key, model or "whisper-1")
    raise ValueError(f"Motore sconosciuto: {engine}")
