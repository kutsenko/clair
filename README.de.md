# CLAIR (KI-CLI-Tools)

English version: [README.md](README.md)

CLAIR ist ein Kommandozeilen-Gateway, das Prompts mit Anhängen an mehrere
KI-Backends schickt: Ollama (lokal oder entfernt), OpenAI, Hugging Face,
xAI (Grok), Google Gemini und Anthropic Claude. Als Anhänge gehen Text, Bilder,
MP4-Videos, PDFs, DOCX-Dokumente und URLs.

## Installation

### Voraussetzungen

- Python 3.11 oder höher
- Das integrierte Modul `venv` (oder [virtualenv](https://virtualenv.pypa.io/))

### Virtuelle Umgebung erstellen und aktivieren

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (cmd.exe)**

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

Verweigert PowerShell das Ausführen von `Activate.ps1`, erlaube lokale Skripte
einmalig mit `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

> **In der virtuellen Umgebung `python` verwenden.** Eine Windows-venv enthält
> nur `python.exe`, kein `python3.exe`. `python3` würde dort einen anderen
> Interpreter oder den Microsoft-Store-Platzhalter starten. `python` funktioniert
> in einer aktiven Umgebung auf allen Plattformen. Alle folgenden Befehle
> verwenden es.

### Abhängigkeiten installieren

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Aktualisiere pip immer über `python -m pip`. Unter Windows bricht
`pip install --upgrade pip` mit *„To modify pip, please run …\python.exe -m pip
install --upgrade pip“* ab.

### Optionale Abhängigkeiten

Installiere diese Extras, wenn du eine erweiterte Dateiverarbeitung brauchst:

- `pypdf` – mit `--extract-text`, um PDF-Text in den Prompt zu übernehmen.
- `python-docx` – mit `--extract-text`, um den Absatztext von DOCX-Dateien einzubinden.
- `pypdfium2` + `Pillow` – rendern PDFs zu PNG-Vorschauen für visionsfähige
  Backends, wenn `--extract-text` **nicht** angegeben ist.
- `Pillow` (allein) – rendert DOCX-Schnappschüsse als Bilder, wenn keine Textextraktion erfolgt.
- `opencv-python` – extrahiert PNG-Frames aus MP4-Videos.

Alle auf einmal installieren:

```bash
python -m pip install -r requirements-optional.txt
```

Fehlende Extras legen die CLI nicht lahm. Die betroffene Funktion gibt eine
Warnung aus, und die Datei wird in einfacherer Form angehängt.

## Backends und API-Schlüssel

Das Backend wählst du mit `-b/--backend`. Standard ist `ollama`.

| Backend | Umgebungsvariable für den Schlüssel | Standard-Host | Standardmodell |
|---------|-------------------------------------|---------------|----------------|
| `ollama` | – | `OLLAMA_HOST` oder `http://localhost:11434` | `gemma4:e4b` |
| `openai` | `OPENAI_API_KEY` | `https://api.openai.com` | `gpt-6.2-sol` |
| `huggingface` | `HUGGINGFACE_API_KEY` | `https://router.huggingface.co` | keines – `-m` angeben |
| `xai` | `XAI_API_KEY` | `https://api.x.ai` | `grok-4.7` |
| `gemini` | `GEMINI_API_KEY` | `https://generativelanguage.googleapis.com` | `gemini-4-carbon` |
| `claude` | `ANTHROPIC_API_KEY` | `https://api.anthropic.com` | `claude-opus-5-5` |

Das Modell überschreibst du mit `-m/--model`, den Host mit `--host`. Bei Ollama
muss das Modell auf dem Server vorhanden sein (`ollama pull gemma4:e4b`).
Alternativ wählst du ein vorhandenes aus `--list-models ollama`.

Das Claude-Backend nutzt das offizielle `anthropic`-Python-SDK (native Messages
API). Für Modelle, die das unterstützen, schaltet es außerdem serverseitige
Refusal-Fallbacks ein: Lehnt das Modell eine Anfrage ab, beantwortet die API
sie mit einem Ersatzmodell.

Umgebungsvariablen setzt du so:

```bash
# Linux / macOS
export OPENAI_API_KEY="sk-..."
export OLLAMA_HOST="http://mein-ollama-server:11434"
```

```powershell
# Windows PowerShell
$env:OPENAI_API_KEY = "sk-..."
$env:OLLAMA_HOST = "http://mein-ollama-server:11434"
```

## Verwendung

```bash
python clair.py -p "Hallo" [-f pfad/zur/datei | -d pfad/zum/ordner | --url https://example.com] [-o [ausgabe.txt]] [-b backend] [-m modell]
```

Beispiele:

```bash
# Einfacher Prompt an das Standard-Backend (Ollama)
python clair.py -p "Hallo"

# Datei mit OpenAI analysieren
python clair.py -p "Analysiere das" -f pfad/zur/datei -b openai

# Bild mit Claude beschreiben und die Antwort streamen
python clair.py -p "Was ist auf dem Bild?" -f foto.png -b claude --stream

# Webseite mit Gemini zusammenfassen
python clair.py -p "Fasse zusammen" --url https://example.com -b gemini

# Jede Datei eines Ordners prüfen, Antworten nach ausgabe_ordner schreiben
python clair.py -p "Prüfe diese Datei" -d pfad/zum/ordner -o ausgabe_ordner

# Verfügbare Modelle eines Backends anzeigen
python clair.py --list-models ollama
python clair.py --list-models claude
```

### Optionen

| Option | Beschreibung |
|--------|--------------|
| `-p, --prompt` | Prompt / Anweisung |
| `-f, --file` | Datei anhängen (mehrfach möglich) |
| `--url` | URL herunterladen und den Inhalt anhängen (mehrfach möglich; nicht mit `-f` kombinierbar) |
| `-t, --type {image,video,doc}` | Erkannten Inhaltstyp für `--url` überschreiben |
| `-d, --directory` | Jede Datei eines Ordners **rekursiv** verarbeiten, eine Anfrage pro Datei |
| `-o, --output [DATEI]` | Antwort in eine Datei schreiben (siehe unten) |
| `-b, --backend` | `ollama`, `openai`, `huggingface`, `xai`, `gemini` oder `claude` |
| `-m, --model` | Modellname (Standardwerte: siehe Tabelle oben) |
| `--host` | API-Host (Standard hängt vom Backend ab) |
| `--list-models BACKEND` | Verfügbare Modelle ausgeben und beenden (nicht mit anderen Optionen kombinierbar) |
| `--stream` | Antwort während der Erzeugung ausgeben |
| `--extract-text` | PDF/DOCX-Text lokal extrahieren statt Seitenvorschauen zu senden |
| `--max-chars N` | Maximale Zeichen pro Textdatei vor dem Kürzen (Standard 200000) |
| `--video-max-frames N` | Maximale Anzahl Frames pro Video (Standard 8) |
| `--video-width N` | Frames auf diese Breite skalieren, `0` = aus (Standard 640) |
| `--video-mode {frames,native}` | `frames` (Standard) extrahiert Einzelbilder; `native` sendet die ganze Videodatei (siehe unten) |
| `--describe-and-combine` | Jedes Bild bzw. jeden Videoframe einzeln beschreiben lassen und die Notizen zu einer Schilderung der Handlung verbinden (siehe unten). Alter Name: `--frame-by-frame` |
| `-v, --verbose` | Mehr Ausgaben (`-v` = INFO, `-vv` = DEBUG) |
| `--debug` | Wie `-vv` |

### Ausgabedateien

Mit `-o` ohne Dateinamen landet die Antwort in `<erste Datei>.txt`, oder in
`response.txt`, wenn nichts angehängt ist. Im Ordnermodus (`-d`) wird jede
Antwort nach `<dateiname>.txt` geschrieben. Zeigt `-o` auf einen Ordner, werden
die Antworten dort unter Beibehaltung der relativen Pfade gespeichert.

### Dokumente und Videos

Standardmäßig rendert die CLI PDF- und DOCX-Dateien zu PNG-Vorschaubildern und
sendet diese an visionsfähige Backends. Fehlen die Vorschau-Werkzeuge, wird das
Dokument als Binärdaten mit einem Hinweis angehängt, wie sich Vorschauen
aktivieren lassen. Mit `--extract-text` wird stattdessen der Dokumenttext
eingebettet: `pypdf` für PDFs, `python-docx` für DOCX-Dateien.

Videos (`.mp4`, `.mov`, `.webm`) werden standardmäßig als extrahierte Frames
gesendet: `--video-max-frames` gleichmäßig verteilte Standbilder in
chronologischer Reihenfolge. Der Prompt nennt dem Modell die Länge des Videos
und den Zeitpunkt jedes Frames, damit es die Szene als zusammenhängenden Ablauf
beschreiben kann.

**`--describe-and-combine`** ist für Modelle gedacht, die nur ein Bild pro
Anfrage annehmen. Es arbeitet in zwei Schritten:

1. Jedes Bild bzw. jeder Frame wird einzeln gesendet, mit seiner Position
   beschriftet (z. B. *„frame 2 of 4 of video 'clip.mp4' at 1.3 s“*). Das erste
   wird kurz beschrieben, jedes weitere nur noch durch das, **was sich seit dem
   vorigen Bild geändert hat**. So folgen die Notizen der Handlung, statt
   dieselbe Szene immer wieder zu beschreiben.
2. Eine abschließende Anfrage ohne Bilder macht aus diesen Notizen eine Antwort
   auf deinen Prompt. Die Handlung steht im Mittelpunkt: die Szene in höchstens
   einem Satz, dann was sich bewegt oder verändert und in welcher Reihenfolge,
   ohne Wiederholungen und ohne abschließende Zusammenfassung.

Ausgegeben (und mit `-o` gespeichert) wird nur die zusammengefasste Antwort.
Mit `-v` erscheinen die Beschreibungen der einzelnen Frames auf stderr. Bei N
Frames sind das N + 1 Anfragen, also langsamer als der Standardmodus. Nimm den
Standardmodus, wann immer das Modell mehrere Bilder auf einmal annimmt.

Mit `--video-mode native` wird stattdessen die ganze Videodatei gesendet. So
sieht das Modell Bewegung und zeitlichen Ablauf, nicht nur einige Standbilder:

| Backend | Natives Video |
|---------|---------------|
| `gemini` | ✅ als `inline_data` (Anfragen unter ca. 20 MB halten; bei größeren Videos kommt eine Warnung) |
| `openai`, `huggingface`, `xai` | als OpenAI-kompatibler `video_url`-Part. Das funktioniert mit Servern, die das unterstützen, z. B. [vLLM](https://docs.vllm.ai/) mit Qwen-VL-Modellen. Die gehosteten APIs von OpenAI, xAI und Hugging Face dokumentieren derzeit nur Bildeingabe. |
| `ollama`, `claude` | ❌ diese APIs nehmen nur Bilder an; clair warnt und extrahiert stattdessen Frames |

Beispiel mit einem Qwen-Multimodalmodell auf einem vLLM-Server:

```bash
export OPENAI_API_KEY=dummy   # vLLM akzeptiert jeden Schlüssel
python clair.py -p "Was passiert in diesem Video?" -f clip.mp4 \
  -b openai --host http://mein-vllm-server:8000 -m Qwen/Qwen3-VL-8B-Instruct \
  --video-mode native
```

`--video-mode native` lässt sich nicht mit `--describe-and-combine` kombinieren.

Der alte Optionsname `--frame-by-frame` funktioniert weiter, gibt aber einen
Hinweis aus, dass er veraltet ist.

## Entwicklung

```bash
python -m pip install -r requirements.txt -r requirements-optional.txt
python -m pytest            # Testsuite ausführen
python clair.py -p "Hallo"  # Smoke-Test (braucht einen erreichbaren Ollama-Server)
```

Formatiert wird mit `black`, gelintet mit `ruff`. Hinweise für Beiträge stehen in
[AGENTS.md](AGENTS.md).

## Lizenz

LGPL v3 – siehe [LICENSE](LICENSE).
