"""TrascriviTutto – app web di trascrizione audio/video senza limiti."""
from __future__ import annotations

import io
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import streamlit as st

from core.audio import ffmpeg_available
from core.downloader import fetch
from core.exporters import FORMATS, export_all
from core.pipeline import JobOptions, transcribe_file
from core.refine import refine_result
from core.transcriber import ENGINES, LOCAL_MODELS

st.set_page_config(page_title="TrascriviTutto", page_icon="🎙️", layout="wide")

LANGUAGES = {
    "Rilevamento automatico": None, "Italiano": "it", "Inglese": "en", "Spagnolo": "es",
    "Francese": "fr", "Tedesco": "de", "Portoghese": "pt", "Romeno": "ro", "Arabo": "ar",
    "Cinese": "zh", "Russo": "ru", "Ucraino": "uk", "Polacco": "pl", "Albanese": "sq",
}


def secret(name: str) -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name, "")


# ---------------- Barra laterale: impostazioni ----------------
with st.sidebar:
    st.header("⚙️ Impostazioni")
    engine = st.selectbox("Motore di trascrizione", list(ENGINES), format_func=ENGINES.get)

    api_key, model = "", ""
    if engine == "local":
        model = st.selectbox(
            "Modello Whisper", LOCAL_MODELS, index=2,
            help="Più grande = più preciso ma più lento. 'small' è un buon compromesso.",
        )
    else:
        env_name = "GROQ_API_KEY" if engine == "groq" else "OPENAI_API_KEY"
        api_key = st.text_input(f"Chiave API ({env_name})", value=secret(env_name), type="password")
        if engine == "groq":
            groq_models = {
                "whisper-large-v3-turbo": "Large v3 Turbo – consigliato",
                "whisper-large-v3": "Large v3 – a volte salta frasi o ripete",
            }
            model = st.selectbox("Modello Groq", list(groq_models), format_func=groq_models.get)
            st.caption("Chiave gratuita su console.groq.com → API Keys")
        else:
            model = "whisper-1"

    st.divider()
    refine_on = st.checkbox(
        "✨ Rifinitura AI del testo", value=True,
        help="Dopo la trascrizione un modello gratuito di Groq ricostruisce le parole tagliate, "
             "corregge errori evidenti e la punteggiatura, senza cambiare il contenuto. "
             "I sottotitoli (SRT/VTT) restano quelli originali.",
    )
    refine_key = api_key if engine == "groq" else ""
    if refine_on and engine != "groq":
        refine_key = st.text_input("Chiave Groq per la rifinitura", value=secret("GROQ_API_KEY"),
                                   type="password")
    st.divider()

    lang_label = st.selectbox(
        "Lingua dell'audio", list(LANGUAGES), index=1,
        help="Indicare la lingua giusta migliora molto la precisione (accenti, apostrofi).",
    )
    quality = st.select_slider(
        "Qualità audio inviata al motore",
        options=["minima", "bassa", "media", "alta", "auto"], value="auto",
        help="'auto' abbassa la qualità da sola per i file molto lunghi. "
             "Per il parlato anche 'bassa' dà ottimi risultati.",
    )
    chunk_min = st.slider("Durata di ogni parte (minuti)", 2, 30, 10,
                          help="I file lunghi vengono divisi in parti e poi riuniti.")
    formats = st.multiselect(
        "Formati di uscita", list(FORMATS), default=["txt", "docx", "pdf"],
        format_func=lambda k: FORMATS[k][0],
    )
    timestamps = st.checkbox("Includi i minutaggi nel testo", value=False)

# ---------------- Pagina principale ----------------
st.title("🎙️ TrascriviTutto")
st.write(
    "Trascrivi **qualsiasi** file audio o video, anche enorme: l'app lo comprime, "
    "ne riduce la qualità e lo divide in parti automaticamente."
)

if not ffmpeg_available():
    st.error("ffmpeg non è installato: leggi il README per installarlo.")
    st.stop()

tab_file, tab_link = st.tabs(["📁 Carica file", "🔗 Link (Drive, YouTube, URL…)"])
with tab_file:
    uploads = st.file_uploader(
        "Trascina qui uno o più file (mp3, wav, m4a, mp4, mov, mkv, ogg, opus, flac…)",
        accept_multiple_files=True,
        key="uploader",
    )
    st.caption(
        "📱 Dal telefono: se il file non compare dopo averlo scelto, selezionalo di nuovo. "
        "⚡ Per file grandi è molto più veloce caricarli su Google Drive e incollare il link "
        "nella scheda **Link**: il trasferimento avviene tra server, non dal tuo telefono."
    )
with tab_link:
    links_text = st.text_area(
        "Un link per riga",
        placeholder="https://drive.google.com/file/d/…\nhttps://www.youtube.com/watch?v=…\n"
                    "https://www.dropbox.com/…\nhttps://sito.it/registrazione.mp3",
        height=140,
    )
    st.caption("I file su Google Drive devono essere condivisi come “Chiunque abbia il link”. "
               "Funzionano anche le cartelle Drive.")

links = [l.strip() for l in (links_text or "").splitlines() if l.strip()]

if st.button("▶️ Avvia trascrizione", type="primary",
             disabled=not (uploads or links) or not formats):
    opts = JobOptions(
        engine=engine, api_key=api_key, model=model, language=LANGUAGES[lang_label],
        quality=quality, chunk_minutes=chunk_min,
    )
    work = Path(tempfile.mkdtemp(prefix="app_"))
    results = []
    try:
        # 1) raccogli tutti i file da elaborare
        jobs: list[tuple[Path, str]] = []
        for up in uploads or []:
            dest = work / "upload" / up.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as fh:
                shutil.copyfileobj(up, fh, length=8 * 1024 * 1024)
            jobs.append((dest, Path(up.name).stem))

        for i, link in enumerate(links):
            with st.status(f"Download: {link[:80]}", expanded=False) as status:
                bar = st.progress(0.0)
                try:
                    paths = fetch(link, work / f"link_{i}",
                                  lambda f, m: bar.progress(min(max(f, 0.0), 1.0), text=m))
                    jobs += [(p, p.stem) for p in paths]
                    status.update(label=f"Scaricato: {link[:80]}", state="complete")
                except Exception as e:
                    status.update(label=f"Errore download: {link[:80]}", state="error")
                    st.error(str(e))

        # 2) trascrivi
        for path, title in jobs:
            with st.status(f"🎧 {title}", expanded=True) as status:
                bar = st.progress(0.0)
                try:
                    share = 0.75 if refine_on else 1.0
                    res = transcribe_file(
                        path, opts, title=title,
                        progress=lambda f, m: bar.progress(min(max(f * share, 0.0), 1.0), text=m),
                    )
                    notes: list[str] = []
                    if refine_on:
                        notes = refine_result(
                            res, refine_key,
                            lambda f, m: bar.progress(min(max(0.75 + 0.25 * f, 0.0), 1.0), text=m),
                        )
                    files = export_all(res, formats, timestamps)
                    results.append({"title": title, "text": res.text, "files": files, "notes": notes,
                                    "info": f"{res.chunks} parti · qualità {res.quality} · "
                                            f"lingua {res.language or 'n/d'}"
                                            + (" · rifinito con AI" if res.refined else "")})
                    status.update(label=f"✅ {title}", state="complete", expanded=False)
                except Exception as e:
                    status.update(label=f"❌ {title}", state="error")
                    st.error(f"{title}: {e}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    st.session_state["results"] = results

# ---------------- Risultati ----------------
results = st.session_state.get("results", [])
if results:
    st.divider()
    st.subheader("📄 Risultati")
    mime = {f"{v[2]}": v[3] for v in FORMATS.values()}

    all_zip = io.BytesIO()
    with zipfile.ZipFile(all_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for r in results:
            for name, data in r["files"].items():
                z.writestr(name, data)
    st.download_button("⬇️ Scarica tutto (ZIP)", all_zip.getvalue(),
                       file_name="trascrizioni.zip", mime="application/zip")

    for idx, r in enumerate(results):
        with st.expander(f"{r['title']} — {r['info']}", expanded=len(results) == 1):
            for note in r.get("notes", []):
                (st.warning if note.startswith("⚠️") else st.info)(note)
            st.text_area("Testo", r["text"], height=300, key=f"txt_{idx}")
            cols = st.columns(max(1, len(r["files"])))
            for n, (col, (name, data)) in enumerate(zip(cols, r["files"].items())):
                ext = name.rsplit(".", 1)[-1]
                label = "⬇️ originale" if name.endswith(" - originale.txt") else f"⬇️ .{ext}"
                col.download_button(label, data, file_name=name,
                                    mime=mime.get(ext, "application/octet-stream"),
                                    key=f"dl_{idx}_{n}")
