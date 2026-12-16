"""Motori di trascrizione: Whisper locale (gratis, senza limiti), Groq e OpenAI."""
from __future__ import annotations

import re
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

# frase di 2-8 parole ripetuta 3+ volte, oppure parola singola ripetuta 5+ volte
LOOP_PHRASE = re.compile(r"\b((?:\S+\s+){1,7}\S+?)(?:[\s,.;]+\1\b){2,}", re.IGNORECASE)
LOOP_WORD = re.compile(r"\b(\w+)(?:[\s,.;]+\1\b){4,}", re.IGNORECASE)


def remove_loops(text: str) -> str:
    """Elimina le frasi ripetute in loop, tipiche di Whisper
    (es. "di un estintore, di un estintore, di un estintore")."""
    prev = None
    while prev != text:
        prev = text
        text = LOOP_PHRASE.sub(r"\1", text)
        text = LOOP_WORD.sub(r"\1", text)
    return text


def clean_segments(segs: list[Segment]) -> list[Segment]:
    """Toglie i loop dentro i segmenti e i segmenti identici ripetuti di fila."""
    out: list[Segment] = []
    repeats = 0
    for s in segs:
        text = remove_loops(s.text).strip()
        if not text:
            continue
        if out and text.lower() == out[-1].text.lower():
            repeats += 1
            if repeats >= 1:
                out[-1] = Segment(out[-1].start, s.end, out[-1].text)
                continue
        else:
            repeats = 0
        out.append(Segment(s.start, s.end, text))
    return out


def request_with_retry(send, attempts: int = 8) -> requests.Response:
    """Esegue la richiesta; se il servizio è occupato aspetta e riprova."""
    for attempt in range(attempts):
        resp = send()
        if resp.status_code == 200:
            return resp
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = resp.headers.get("retry-after")
            try:
                delay = float(wait) if wait else 5 * (2 ** attempt)
            except ValueError:
                delay = 5 * (2 ** attempt)
            if delay > 300:
                raise RuntimeError(
                    "Limite giornaliero del piano gratuito raggiunto: riprova più tardi."
                )
            time.sleep(min(delay, 120))
            continue
        raise RuntimeError(f"Errore API {resp.status_code}: {resp.text[:300]}")
    raise RuntimeError("Il servizio è sovraccarico, riprova più tardi.")


def repair_segments(segs: list[Segment], full_text: str) -> list[Segment]:
    """Se nei segmenti mancano pezzi di parola (es. 'dell' invece di "dell'acqua")
    ma il testo intero è completo, ricostruisce i segmenti dal testo intero
    mantenendo i tempi."""
    from difflib import SequenceMatcher

    seg_words: list[str] = []
    first_idx: list[int] = []
    for s in segs:
        first_idx.append(len(seg_words))
        seg_words.extend(s.text.split())
    full_words = full_text.split()
    if not seg_words or seg_words == full_words:
        return segs
    # ripara solo se il testo intero contiene davvero più caratteri
    if len(full_text) <= len(" ".join(seg_words)):
        return segs

    jmap = [0] * (len(seg_words) + 1)
    sm = SequenceMatcher(None, seg_words, full_words, autojunk=False)
    if sm.ratio() < 0.6:  # troppo diversi: meglio non toccare nulla
        return segs
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        for i in range(i1, i2):
            if tag == "equal":
                jmap[i] = j1 + (i - i1)
            elif tag == "replace":
                jmap[i] = j1 + (i - i1) * (j2 - j1) // (i2 - i1)
            else:  # delete
                jmap[i] = j1
    jmap[len(seg_words)] = len(full_words)

    bounds = [jmap[i] for i in first_idx] + [len(full_words)]
    bounds[0] = 0
    for k in range(1, len(bounds)):
        bounds[k] = max(bounds[k], bounds[k - 1])
    out = []
    for k, s in enumerate(segs):
        text = " ".join(full_words[bounds[k]:bounds[k + 1]]).strip()
        out.append(Segment(s.start, s.end, text or s.text))
    return out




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

        def send():
            with open(path, "rb") as fh:
                return requests.post(
                    f"{self.base_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    data=data,
                    files={"file": (path.name, fh, mime)},
                    timeout=900,
                )

        j = request_with_retry(send).json()
        segs = [
            Segment(float(s["start"]), float(s["end"]), s["text"].strip())
            for s in (j.get("segments") or [])
            if s.get("text", "").strip()
        ]
        full = (j.get("text") or "").strip()
        if not segs and full:
            segs = [Segment(0.0, float(j.get("duration") or 0), full)]
        elif full:
            segs = repair_segments(segs, full)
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
