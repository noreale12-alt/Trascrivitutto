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
from .transcriber import remove_loops, request_with_retry

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
# In ordine di preferenza: se uno ha esaurito il limite gratuito si passa al successivo.
REFINE_MODELS = [
    "openai/gpt-oss-120b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]
BATCH_CHARS = 1500

SYSTEM_PROMPT = """Sei un correttore di trascrizioni automatiche. Ricevi blocchi di testo \
numerati come ⟦1⟧, ⟦2⟧, … trascritti da una registrazione parlata.
Per ogni blocco correggi SOLO:
- parole tagliate o incomplete quando il contesto rende ovvia la parola giusta \
(es. "dell che scorre all" → "dell'acqua che scorre all'interno"; "pi" → "più");
- parole riconosciute male in modo evidente (es. "istintore" → "estintore");
- punteggiatura (punti a fine frase; virgole solo dove servono davvero, mai tra ogni parola), \
maiuscole, accenti e apostrofi.
Puoi dividere un blocco molto lungo in più paragrafi lasciando una riga vuota.
NON riassumere, NON togliere frasi o parole, NON aggiungere informazioni, NON ripetere frasi, \
NON sostituire parole corrette con altre (es. non cambiare "sala" in "stalla"), NON cambiare lo stile parlato.
Se non sei sicuro di una correzione, lascia il testo com'è.
PAROLE TAGLIATE INCERTE: quando una parola è tagliata (es. "l", "dell", "quant", "perch") \
e la parola giusta NON è assolutamente certa dalla frase stessa, scrivi la tua ipotesi \
seguita da [?], per esempio "fuoriesce comunque l'acqua[?]" o "e quant'altro[?]". \
Non inventare mai parole nuove che cambiano il contenuto (es. aggiungere "gas" a un elenco).
ATTENZIONE AL SIGNIFICATO: non trasformare mai una parola nel suo contrario \
(es. "incompestibile" è quasi certamente "un combustibile", NON "incombustibile"; \
"infiammabile" resta "infiammabile"). Non sostituire una parola con un'altra solo \
perché suona simile, se cambia il senso tecnico della frase.
Mantieni i termini tecnici usati da chi parla (es. "anidride carbonica" resta così, \
non diventa "diossido di carbonio"; "acqua" non diventa "fluido").
Scrivi solo testo semplice: niente grassetto, asterischi, titoli o elenchi.
Rispondi nella stessa lingua del testo, restituendo TUTTI i blocchi con gli stessi \
marcatori ⟦n⟧ e nient'altro."""

MARK = re.compile(r"⟦(\d+)⟧")
WORD = re.compile(r"[\wàèéìòóù]+", re.IGNORECASE)


def _is_safe(original: str, new: str) -> bool:
    """Accetta la correzione solo se è davvero una correzione, non una riscrittura."""
    from difflib import SequenceMatcher

    if not (0.85 <= len(new) / max(1, len(original)) <= 1.35):
        return False
    if len(remove_loops(new)) < len(new) * 0.95:  # l'AI ha creato ripetizioni
        return False
    a = [w.lower() for w in WORD.findall(original)]
    b = [w.lower() for w in WORD.findall(new)]
    sm = SequenceMatcher(None, a, b, autojunk=False)
    # quasi tutte le parole originali devono restare (le parole tagliate contano come cambiate)
    kept = sum(bl.size for bl in sm.get_matching_blocks())
    return kept >= 0.8 * len(a) and sm.ratio() >= 0.8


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


class ModelUnavailable(Exception):
    """Il modello non si può usare ora (limite giornaliero, rimosso, non abilitato)."""


def _call(api_key: str, model: str, user_text: str, max_tokens: int) -> str:
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
    }
    if model.startswith("openai/gpt-oss"):
        # modello "ragionante": poco ragionamento, più spazio per la risposta
        body["reasoning_effort"] = "low"
        body["max_tokens"] = max_tokens + 2000

    def send():
        return requests.post(GROQ_CHAT_URL, headers={"Authorization": f"Bearer {api_key}"},
                             json=body, timeout=180)

    try:
        data = request_with_retry(send).json()
    except RuntimeError as e:
        msg = str(e)
        if "giornaliero" in msg or any(c in msg for c in ("Errore API 400", "Errore API 403",
                                                         "Errore API 404")):
            raise ModelUnavailable(msg) from e
        raise
    return data["choices"][0]["message"].get("content") or ""


# Parole il cui significato è l'opposto di una parola simile: se l'AI le introduce
# e chi parla non le ha dette, vengono segnalate da verificare.
RISKY_WORDS = re.compile(
    r"\b(incombustibil\w*|ininfiammabil\w*|non\s+infiammabil\w*|non\s+combustibil\w*|"
    r"non\s+tossic\w*|atossic\w*|innocu\w*|non\s+pericolos\w*|"
    r"non\s+conduttiv\w*|isolant\w*|vietat\w*|obbligatori\w*|consentit\w*)\b",
    re.IGNORECASE,
)


def flag_risky(original: str, new: str) -> str:
    """Se il testo corretto contiene una parola 'pericolosa' che non c'era nell'originale,
    la segnala tra parentesi quadre con la parola sentita nell'audio."""
    from difflib import get_close_matches

    orig_low = original.lower()
    orig_words = WORD.findall(orig_low)

    def mark(m: re.Match) -> str:
        word = m.group(0)
        if word.lower() in orig_low:
            return word
        target = word.lower().split()[-1]
        cands = get_close_matches(target, orig_words, n=4, cutoff=0.6)
        same_start = [c for c in cands if c[:2] == target[:2]]
        heard = (same_start or cands or [None])[0]
        hint = f"nell'audio: «{heard}»" if heard else "non detto nell'audio"
        return f"{word} [⚠️ da verificare, {hint}]"

    return RISKY_WORDS.sub(mark, new)


def _clean(text: str) -> str:
    text = re.sub(r"\*\*|__|(?<!\w)\*(?!\s)|(?<!\s)\*(?!\w)", "", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"').replace("\u2011", "-")
    return text


def _parse(output: str, expected: list[int]) -> dict[int, str]:
    parts = MARK.split(_clean(output))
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
    """Imposta res.refined con i paragrafi corretti.
    Restituisce i messaggi da mostrare (riepilogo e avvisi)."""
    progress = progress or (lambda f, m: None)
    if not api_key:
        return ["⚠️ Rifinitura AI saltata: manca la chiave Groq."]

    paras = paragraphs(res, use_refined=False)
    refined: list[tuple[float, str]] = []
    notes: list[str] = []
    models = list(REFINE_MODELS)
    stats = {"corretti": 0, "scartati": 0, "non_elaborati": 0}
    batches = _batches(paras)

    for b, idxs in enumerate(batches):
        progress(b / len(batches), f"Rifinitura AI {b + 1} di {len(batches)}…")
        user_text = "\n\n".join(f"⟦{n}⟧\n{paras[i][1]}" for n, i in enumerate(idxs, 1))
        chars = sum(len(paras[i][1]) for i in idxs)
        fixed: dict[int, str] = {}
        while models:
            try:
                output = _call(api_key, models[0], user_text,
                               max_tokens=min(8000, chars // 2 + 500))
                fixed = _parse(output, list(range(1, len(idxs) + 1)))
                break
            except ModelUnavailable as e:
                notes.append(f"⚠️ Modello {models[0]} non disponibile ({str(e)[:90]}).")
                models.pop(0)
                if models:
                    notes.append(f"↪️ Passo al modello {models[0]}.")
            except Exception as e:
                notes.append(f"⚠️ Una parte non è stata rifinita: {str(e)[:120]}")
                break

        for n, i in enumerate(idxs, 1):
            start, original = paras[i]
            new = fixed.get(n)
            if not new:
                stats["non_elaborati"] += 1
                refined.append((start, original))
            elif not _is_safe(original, new):
                # secondo tentativo con il paragrafo da solo
                retry = None
                if models:
                    try:
                        out = _call(api_key, models[0], f"⟦1⟧\n{original}",
                                    max_tokens=min(8000, len(original) // 2 + 500))
                        retry = _parse(out, [1]).get(1)
                    except Exception:
                        retry = None
                if retry and _is_safe(original, retry):
                    new = flag_risky(original, retry)
                else:
                    stats["scartati"] += 1
                    refined.append((start, original))
                    continue
                stats["corretti"] += 1
                for piece in re.split(r"\n\s*\n", new):
                    if piece.strip():
                        refined.append((start, piece.strip()))
            else:
                new = flag_risky(original, new)
                stats["corretti"] += 1
                for piece in re.split(r"\n\s*\n", new):
                    if piece.strip():
                        refined.append((start, piece.strip()))
        if not models:
            notes.append("⚠️ Tutti i modelli AI gratuiti hanno esaurito il limite di oggi: "
                         "il resto del testo è rimasto non rifinito. Riprova domani.")
            # i paragrafi rimanenti restano originali
            for i in [x for bb in batches[b + 1:] for x in bb]:
                stats["non_elaborati"] += 1
                refined.append(paras[i])
            break

    progress(1.0, "Rifinitura completata")
    res.refined = refined if stats["corretti"] else None
    total = len(paras)
    summary = (f"✨ Rifinitura AI: {stats['corretti']} paragrafi corretti su {total}")
    if stats["scartati"]:
        summary += f", {stats['scartati']} lasciati com'erano perché l'AI li cambiava troppo"
    if stats["non_elaborati"]:
        summary += f", {stats['non_elaborati']} non elaborati"
    flagged = sum(t.count("[⚠️ da verificare") for _s, t in refined)
    guessed = sum(t.count("[?]") for _s, t in refined)
    if flagged:
        word = "parola segnata" if flagged == 1 else "parole segnate"
        notes.insert(0, f"⚠️ {flagged} {word} con [⚠️ da verificare]: l'AI potrebbe aver "
                        "cambiato il significato. Controlla ascoltando l'audio.")
    if guessed:
        word = "parola ricostruita" if guessed == 1 else "parole ricostruite"
        notes.append(f"ℹ️ {guessed} {word} per ipotesi, segnate con [?]: nell'audio erano "
                     "tagliate. Verificale se sono importanti.")
    return [summary + "."] + notes
