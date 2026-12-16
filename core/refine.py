"""Rifinitura del testo con un modello linguistico gratuito di Groq.

Corregge parole tagliate, errori di riconoscimento evidenti, punteggiatura e
maiuscole, senza riassumere né cambiare il contenuto. I minutaggi dei
paragrafi restano quelli originali.
"""
from __future__ import annotations

import re
from typing import Callable

import requests

from .exporters import paragraphs
from .pipeline import TranscriptResult
from .transcriber import request_with_retry

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
REFINE_MODEL = "llama-3.3-70b-versatile"
BATCH_CHARS = 3000

SYSTEM_PROMPT = """Sei un correttore di trascrizioni automatiche. Ricevi blocchi di testo \
numerati come ⟦1⟧, ⟦2⟧, … trascritti da una registrazione parlata.
Per ogni blocco correggi SOLO:
- parole tagliate o incomplete quando il contesto rende ovvia la parola giusta \
(es. "dell che scorre all" → "dell'acqua che scorre all'interno"; "pi" → "più");
- parole riconosciute male in modo evidente (es. "istintore" → "estintore");
- punteggiatura, maiuscole, accenti e apostrofi.
Puoi dividere un blocco molto lungo in più paragrafi lasciando una riga vuota.
NON riassumere, NON togliere frasi, NON aggiungere informazioni, NON cambiare lo stile parlato.
Se non sei sicuro di una correzione, lascia il testo com'è.
Rispondi nella stessa lingua del testo, restituendo TUTTI i blocchi con gli stessi \
marcatori ⟦n⟧ e nient'altro."""

MARK = re.compile(r"⟦(\d+)⟧")


def _batches(paras: list[tuple[float, str]]) -> list[list[int]]:
    out, cur, size = [], [], 0
    for i, (_s, text) in enumerate(paras):
        if cur and size + len(text) > BATCH_CHARS:
            out.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += len(text)
    if cur:
        out.append(cur)
    return out


def _call(api_key: str, user_text: str, max_tokens: int) -> str:
    def send():
        return requests.post(
            GROQ_CHAT_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": REFINE_MODEL,
                "temperature": 0,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_text},
                ],
            },
            timeout=180,
        )

    return request_with_retry(send).json()["choices"][0]["message"]["content"]


def _parse(output: str, expected: list[int]) -> dict[int, str]:
    parts = MARK.split(output)
    found: dict[int, str] = {}
    for k in range(1, len(parts) - 1, 2):
        try:
            found[int(parts[k])] = parts[k + 1].strip()
        except ValueError:
            continue
    return {i: found[i] for i in expected if i in found and found[i]}


def refine_result(
    res: TranscriptResult,
    api_key: str,
    progress: Callable[[float, str], None] | None = None,
) -> list[str]:
    """Imposta res.refined con i paragrafi corretti. Restituisce eventuali avvisi."""
    progress = progress or (lambda f, m: None)
    if not api_key:
        return ["Rifinitura AI saltata: manca la chiave Groq."]

    paras = paragraphs(res, use_refined=False)
    refined: list[tuple[float, str]] = []
    warnings: list[str] = []
    batches = _batches(paras)
    for b, idxs in enumerate(batches):
        progress(b / len(batches), f"Rifinitura AI {b + 1} di {len(batches)}…")
        # numerazione 1..n dentro al blocco
        user_text = "\n\n".join(f"⟦{n}⟧\n{paras[i][1]}" for n, i in enumerate(idxs, 1))
        chars = sum(len(paras[i][1]) for i in idxs)
        try:
            output = _call(api_key, user_text, max_tokens=min(8000, chars // 2 + 500))
            fixed = _parse(output, list(range(1, len(idxs) + 1)))
        except Exception as e:  # in caso di errore si tiene il testo originale
            fixed = {}
            msg = str(e)
            if "giornaliero" in msg:
                warnings.append("Limite giornaliero della rifinitura raggiunto: "
                                "una parte del testo è rimasta non rifinita.")
                # inutile insistere: il resto resta originale
                for i in [x for bb in batches[b:] for x in bb]:
                    refined.append(paras[i])
                break
            warnings.append(f"Rifinitura non riuscita per una parte: {msg[:120]}")

        for n, i in enumerate(idxs, 1):
            start, original = paras[i]
            new = fixed.get(n)
            # sicurezza: se il testo cambia troppo di lunghezza, tieni l'originale
            if not new or not (0.75 <= len(new) / max(1, len(original)) <= 1.4):
                refined.append((start, original))
                continue
            for piece in re.split(r"\n\s*\n", new):
                if piece.strip():
                    refined.append((start, piece.strip()))
    progress(1.0, "Rifinitura completata")
    res.refined = refined
    return warnings
