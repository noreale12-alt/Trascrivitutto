"""Esportazione della trascrizione: TXT, Word, PDF, SRT, VTT, Markdown, JSON."""
from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path

from .pipeline import TranscriptResult


def ts(sec: float, sep: str = ",", millis: bool = True) -> str:
    sec = max(0.0, sec)
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    base = f"{h:02d}:{m:02d}:{s:02d}"
    return f"{base}{sep}{int((sec % 1) * 1000):03d}" if millis else base


SENTENCE_END = (".", "?", "!", "…", ".\"", "?\"", "!\"")


def paragraphs(res: TranscriptResult, target_chars: int = 700, hard_max: int = 2000,
               use_refined: bool = True) -> list[tuple[float, str]]:
    """Raggruppa i segmenti in paragrafi, andando a capo solo a fine frase.
    Se c'è la rifinitura AI, restituisce quei paragrafi."""
    if use_refined and res.refined:
        return list(res.refined)
    out: list[tuple[float, str]] = []
    cur: list[str] = []
    start, prev_end = 0.0, None
    for s in res.segments:
        if cur:
            gap = s.start - (prev_end or s.start)
            length = sum(len(t) for t in cur)
            at_sentence_end = cur[-1].rstrip().endswith(SENTENCE_END)
            if (at_sentence_end and (gap > 1.5 or length > target_chars)) or length > hard_max:
                out.append((start, " ".join(cur)))
                cur = []
        if not cur:
            start = s.start
        cur.append(s.text)
        prev_end = s.end
    if cur:
        out.append((start, " ".join(cur)))
    return out


def header_lines(res: TranscriptResult) -> list[str]:
    return [
        f"File: {res.source}",
        f"Durata: {ts(res.duration, millis=False)}",
        f"Lingua: {res.language or 'n/d'}",
        f"Data: {datetime.now():%d/%m/%Y %H:%M}",
    ]


def to_txt(res: TranscriptResult, timestamps: bool) -> bytes:
    if timestamps:
        body = "\n".join(f"[{ts(s.start, millis=False)}] {s.text}" for s in res.segments)
    else:
        body = "\n\n".join(t for _, t in paragraphs(res))
    return (body + "\n").encode("utf-8")


def to_md(res: TranscriptResult, timestamps: bool) -> bytes:
    lines = [f"# {res.title}", "", *[f"- {h}" for h in header_lines(res)], ""]
    for start, text in paragraphs(res):
        lines.append(f"**[{ts(start, millis=False)}]** {text}" if timestamps else text)
        lines.append("")
    return "\n".join(lines).encode("utf-8")


def to_srt(res: TranscriptResult, _ts: bool = True) -> bytes:
    blocks = [
        f"{i}\n{ts(s.start)} --> {ts(s.end)}\n{s.text}\n"
        for i, s in enumerate(res.segments, 1)
    ]
    return "\n".join(blocks).encode("utf-8")


def to_vtt(res: TranscriptResult, _ts: bool = True) -> bytes:
    blocks = ["WEBVTT\n"] + [
        f"{ts(s.start, '.')} --> {ts(s.end, '.')}\n{s.text}\n" for s in res.segments
    ]
    return "\n".join(blocks).encode("utf-8")


def to_json(res: TranscriptResult, _ts: bool = True) -> bytes:
    data = {
        "titolo": res.title,
        "file": res.source,
        "durata_secondi": round(res.duration, 2),
        "lingua": res.language,
        "testo": res.text,
        "rifinito_con_ai": bool(res.refined),
        "segmenti": [
            {"inizio": round(s.start, 2), "fine": round(s.end, 2), "testo": s.text}
            for s in res.segments
        ],
    }
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")


def to_docx(res: TranscriptResult, timestamps: bool) -> bytes:
    from docx import Document
    from docx.shared import Pt, RGBColor

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    doc.add_heading(res.title, level=1)
    meta = doc.add_paragraph()
    run = meta.add_run("  ·  ".join(header_lines(res)))
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    for start, text in paragraphs(res):
        p = doc.add_paragraph()
        if timestamps:
            r = p.add_run(f"[{ts(start, millis=False)}] ")
            r.bold = True
            r.font.color.rgb = RGBColor(0x1F, 0x5F, 0xAA)
        p.add_run(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/arial.ttf",
    str(Path(__file__).parent / "fonts" / "DejaVuSans.ttf"),
]


def to_pdf(res: TranscriptResult, timestamps: bool) -> bytes:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    font = next((f for f in FONT_CANDIDATES if Path(f).exists()), None)
    if font:
        pdf.add_font("Uni", fname=font)
        family = "Uni"
        clean = lambda t: t  # noqa: E731
    else:  # senza font Unicode: solo caratteri latini
        family = "Helvetica"
        clean = lambda t: t.encode("latin-1", "replace").decode("latin-1")  # noqa: E731

    pdf.set_font(family, size=16)
    pdf.multi_cell(0, 9, clean(res.title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(family, size=8)
    pdf.set_text_color(110, 110, 110)
    pdf.multi_cell(0, 5, clean("  ·  ".join(header_lines(res))), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font(family, size=11)
    for start, text in paragraphs(res):
        line = f"[{ts(start, millis=False)}] {text}" if timestamps else text
        pdf.multi_cell(0, 6, clean(line), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
    return bytes(pdf.output())


# chiave -> (etichetta, funzione, estensione, mime)
FORMATS = {
    "txt": ("Testo (.txt)", to_txt, "txt", "text/plain"),
    "docx": ("Word (.docx)", to_docx, "docx",
             "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "pdf": ("PDF (.pdf)", to_pdf, "pdf", "application/pdf"),
    "srt": ("Sottotitoli (.srt)", to_srt, "srt", "application/x-subrip"),
    "vtt": ("Sottotitoli web (.vtt)", to_vtt, "vtt", "text/vtt"),
    "md": ("Markdown (.md)", to_md, "md", "text/markdown"),
    "json": ("JSON (.json)", to_json, "json", "application/json"),
}


def export_all(res: TranscriptResult, formats: list[str], timestamps: bool = False) -> dict[str, bytes]:
    """Restituisce {nome_file: contenuto} per ogni formato scelto."""
    safe = "".join(c if c.isalnum() or c in " ._-" else "_" for c in res.title).strip() or "trascrizione"
    out = {}
    for key in formats:
        _label, fn, ext, _mime = FORMATS[key]
        out[f"{safe}.{ext}"] = fn(res, timestamps)
    if res.refined:
        # copia di sicurezza: il testo originale, prima della rifinitura AI
        raw = "\n\n".join(t for _s, t in paragraphs(res, use_refined=False))
        out[f"{safe} - originale.txt"] = (raw + "\n").encode("utf-8")
    return out
