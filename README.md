# 🎙️ TrascriviTutto

App web per trascrivere **qualsiasi** file audio o video, anche molto pesante, e scaricare il testo nel formato che preferisci.

## Cosa fa

- **Qualsiasi formato in entrata**: mp3, wav, m4a, aac, ogg, opus, flac, wma, amr, mp4, mov, mkv, avi, webm… (tutto ciò che ffmpeg sa leggere)
- **Link**: Google Drive (file e cartelle), Dropbox, YouTube, Vimeo e oltre 1000 siti, link diretti a file
- **File pesanti senza problemi**: l'app in automatico
  1. estrae solo l'audio (scarta il video),
  2. lo **comprime** (mono, Opus a basso bitrate: un'ora pesa circa 15 MB),
  3. **riduce la qualità** da sola per i file molto lunghi (modalità *auto*),
  4. lo **divide in parti**, trascrive ogni parte e le **riunisce** con i minutaggi corretti.
- **Formati in uscita**: TXT, Word (.docx), PDF, SRT, VTT (sottotitoli), Markdown, JSON — più uno ZIP con tutto
- **Più file insieme** e più link insieme
- **Tre motori**:
  | Motore | Costo | Limiti | Velocità |
  |---|---|---|---|
  | Locale (Whisper) | Gratis | Nessuno | Dipende dal computer |
  | Groq | Gratis con chiave | Limite orario del piano gratuito (l'app aspetta e riprova da sola) | Molto veloce |
  | OpenAI | A pagamento | — | Veloce |

---

## 1. Caricare il progetto su GitHub (dal browser, senza programmi)

1. Estrai lo zip sul computer.
2. Vai su [github.com/new](https://github.com/new), scegli un nome (es. `trascrivitutto`) e crea il repository.
3. Nella pagina del repository clicca **“uploading an existing file”**.
4. Trascina **il contenuto** della cartella estratta (non lo zip!) e premi **Commit changes**.

> La cartella `.streamlit` inizia con un punto: su Mac/Windows potrebbe essere nascosta. Su Mac premi `Cmd+Shift+.` per vederla; su Windows attiva “Elementi nascosti” in Esplora file. Serve per alzare il limite di caricamento a 4 GB.

Oppure da terminale:
```bash
cd trascrivitutto
git init && git add . && git commit -m "Prima versione"
git branch -M main
git remote add origin https://github.com/TUO-UTENTE/trascrivitutto.git
git push -u origin main
```

## 2. Mettere l'app online o avviarla

### A) Sul tuo computer (consigliato per file enormi e uso senza limiti)
Serve [Python 3.10+](https://www.python.org/downloads/).
- **Windows**: doppio clic su `avvia.bat`
- **Mac/Linux**: `bash avvia.sh`

Si apre il browser su `http://localhost:8501`. Il primo avvio scarica le librerie e il modello Whisper (qualche minuto).
ffmpeg viene incluso automaticamente tramite `imageio-ffmpeg`; se preferisci quello di sistema: `winget install ffmpeg` (Windows), `brew install ffmpeg` (Mac), `sudo apt install ffmpeg` (Linux).

### B) Streamlit Community Cloud (gratis, link pubblico)
1. Vai su [share.streamlit.io](https://share.streamlit.io) e accedi con GitHub.
2. **Create app** → scegli il repository, file principale `app.py` → **Deploy**.
3. (Opzionale) **Settings → Secrets** e incolla:
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
Nel cloud gratuito il computer è piccolo: per la velocità usa il motore **Groq**; il motore locale funziona con i modelli `tiny`/`base`/`small` ma è lento.

### C) Hugging Face Spaces (gratis, più potente)
1. Crea uno Space di tipo **Docker** su [huggingface.co/new-space](https://huggingface.co/new-space).
2. Carica i file del progetto e, in cima al README dello Space, aggiungi:
   ```yaml
   ---
   title: TrascriviTutto
   sdk: docker
   app_port: 8501
   ---
   ```

### D) Docker (qualsiasi server)
```bash
docker build -t trascrivitutto .
docker run -p 8501:8501 -e GROQ_API_KEY=gsk_... trascrivitutto
```

## 3. Chiave Groq gratuita (facoltativa)
1. Registrati su [console.groq.com](https://console.groq.com).
2. **API Keys → Create API Key**, copiala.
3. Incollala nell'app (barra laterale) oppure nei Secrets.

## 4. Uso da riga di comando
```bash
python cli.py registrazione.mp4 -f txt docx pdf
python cli.py "https://drive.google.com/file/d/XXXX/view" --lang it
GROQ_API_KEY=gsk_... python cli.py lezione.mp3 --engine groq --quality bassa
```

## Consigli
- **Google Drive**: il file deve essere condiviso come *“Chiunque abbia il link”*.
- **Qualità**: per il parlato anche *bassa* va benissimo; *minima* solo per file lunghissimi.
- **Precisione**: col motore locale, `medium` o `large-v3-turbo` sono più precisi di `small` (servono più RAM e tempo).
- **YouTube dai server cloud**: a volte YouTube blocca i download dai server; in quel caso usa l'app sul tuo computer.

## Struttura
```
app.py              interfaccia web (Streamlit)
cli.py              uso da terminale
core/audio.py       compressione, riduzione qualità, suddivisione (ffmpeg)
core/downloader.py  download da Drive, Dropbox, YouTube, URL
core/transcriber.py motori Whisper locale / Groq / OpenAI
core/pipeline.py    flusso completo
core/exporters.py   TXT, DOCX, PDF, SRT, VTT, MD, JSON
```

Licenza MIT.
