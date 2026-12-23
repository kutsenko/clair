# CLAIR (KI-CLI-Tools)

English version: [README.md](README.md)

CLAIR ist ein Kommandozeilen-Gateway, das Prompts mit Anhängen an mehrere
KI-Backends schickt: Ollama (lokal oder entfernt), OpenAI, Hugging Face,
xAI (Grok), Google Gemini und Anthropic Claude. Als Anhänge gehen Text, Bilder,
MP4-Videos, PDFs, DOCX-Dokumente und URLs.

## Installation

Du brauchst Python 3.11 oder höher. Nach der Installation steht der Befehl
`clair` in jedem Ordner bereit, ohne dass eine virtuelle Umgebung aktiv sein muss.

### Empfohlen: pipx

[pipx](https://pipx.pypa.io/) installiert clair in eine eigene Umgebung und legt
den Befehl in den `PATH`.

**Linux / macOS** (pipx über den Paketmanager installieren, z. B.
`sudo apt install pipx` oder `brew install pipx`)

```bash
pipx ensurepath
pipx install "clair[all] @ git+https://github.com/kutsenko/clair.git"
```

**Windows (PowerShell)**

```powershell
py -m pip install --user pipx
py -m pipx ensurepath
py -m pipx install "clair[all] @ git+https://github.com/kutsenko/clair.git"
```

Öffne danach ein neues Terminal, damit der geänderte `PATH` wirkt, und prüfe die
Installation mit `clair --help`.

Aus einem lokalen Checkout installierst du mit `pipx install ".[all]"`. Zum
Aktualisieren führst du denselben Installationsbefehl mit `--force` erneut aus.
Entfernen lässt sich clair mit `pipx uninstall clair`.

### Alternative: virtuelle Umgebung

In einem Checkout dieses Repositorys. `clair` ist dann nur verfügbar, solange die
Umgebung aktiv ist.

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[all]"
```

```powershell
# Windows PowerShell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install ".[all]"
```

Verweigert PowerShell das Ausführen von `Activate.ps1`, erlaube lokale Skripte
einmalig mit `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Optionale Abhängigkeiten

`[all]` in den Befehlen oben enthält die Extras für die erweiterte
Dateiverarbeitung. Lass es für eine minimale Installation weg. Die Extras sind:

- `pypdf` – mit `--extract-text`, um PDF-Text in den Prompt zu übernehmen.
- `python-docx` – mit `--extract-text`, um den Absatztext von DOCX-Dateien einzubinden.
- `pypdfium2` + `Pillow` – rendern PDFs zu PNG-Vorschauen für visionsfähige
  Backends, wenn `--extract-text` **nicht** angegeben ist.
- `Pillow` (allein) – rendert DOCX-Schnappschüsse als Bilder, wenn keine Textextraktion erfolgt.
  Außerdem wandelt es Bilder, die die Modelle nicht lesen können (AVIF, TIFF, BMP,
  aus dem Web oft unter `.jpg` gespeichert), in JPEG um; `pillow-heif` ergänzt
  HEIC-Fotos von Handys. Das echte Format wird am Dateiinhalt erkannt, nicht am Namen.
- `opencv-python` – extrahiert PNG-Frames aus MP4-Videos.

Fehlende Extras legen die CLI nicht lahm. Die betroffene Funktion gibt eine
Warnung aus, und die Datei wird in einfacherer Form angehängt.

## Backends und API-Schlüssel

Das Backend wählst du mit `-b/--backend`. Standard ist `ollama`.

| Backend | Umgebungsvariable für den Schlüssel | Standard-Host | Standardmodell |
|---------|-------------------------------------|---------------|----------------|
| `ollama` | – | `OLLAMA_HOST` oder `http://localhost:11434` | `gemma4:e4b` |
| `llamacpp` | `LLAMACPP_API_KEY` (nur wenn der Server einen Schlüssel hat) | `LLAMACPP_HOST` oder `http://localhost:8080` | das Modell, das der Server bereitstellt |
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

### llama.cpp

`-b llamacpp` spricht mit `llama-server` aus [llama.cpp](https://github.com/ggml-org/llama.cpp)
über dessen OpenAI-kompatible API. Die Adresse darf auf `/v1` enden, so wie
`llama-server` sie ausgibt. Das Modell ist das, das der Server bereitstellt;
`-m` ist nicht nötig. Für Bilder muss der Server mit dem Projektor des Modells
(`--mmproj`) gestartet sein.

Denkende Modelle wie Qwen3 denken vor der Antwort nach, oft tausende Tokens und
minutenlang, und clair zeigt nur die Antwort. `--no-thinking` bittet sie, sofort
zu antworten (auch bei Ollama): Sekunden statt Minuten für eine
Bildbeschreibung, bei schwierigen Fragen aber weniger sorgfältig. Endet das
Denken am Token-Limit des Servers vor der Antwort, sagt clair das.

```bash
clair --list-models llamacpp
clair -b llamacpp -p "Beschreibe das Bild" -f foto.jpg --no-thinking
```

### Umgebungsvariablen und Konfigurationsdatei

clair liest diese Variablen. Jede lässt sich auch in
`~/.config/clair/config.toml` setzen; eine in der Umgebung gesetzte Variable hat
Vorrang. `clair --init-config` legt die Datei mit allen Variablen an (nur für
dich lesbar, weil sie Schlüssel enthalten kann).

| Variable | Wofür |
|----------|-------|
| `OLLAMA_HOST` | Ollama-Server |
| `LLAMACPP_HOST`, `LLAMACPP_API_KEY` | llama.cpp-Server |
| `OPENAI_API_KEY` | OpenAI |
| `HUGGINGFACE_API_KEY` | Hugging Face |
| `XAI_API_KEY` | xAI |
| `GEMINI_API_KEY` | Gemini |
| `ANTHROPIC_API_KEY` | Claude |

```toml
# ~/.config/clair/config.toml
OLLAMA_HOST = "http://mein-ollama-server:11434"
LLAMACPP_HOST = "http://mein-llama-server:8080/v1"
OPENAI_API_KEY = "sk-..."
```

Oder in der Shell:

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
clair -p "Hallo" [-f pfad/zur/datei | -d pfad/zum/ordner | --url https://example.com] [-o [ausgabe.txt]] [-b backend] [-m modell]
```

Beispiele:

```bash
# Einfacher Prompt an das Standard-Backend (Ollama)
clair -p "Hallo"

# Datei mit OpenAI analysieren
clair -p "Analysiere das" -f pfad/zur/datei -b openai

# Bild mit Claude beschreiben und die Antwort streamen
clair -p "Was ist auf dem Bild?" -f foto.png -b claude --stream

# Webseite mit Gemini zusammenfassen
clair -p "Fasse zusammen" --url https://example.com -b gemini

# Jede Datei eines Ordners prüfen, Antworten nach ausgabe_ordner schreiben
clair -p "Prüfe diese Datei" -d pfad/zum/ordner -o ausgabe_ordner

# Verfügbare Modelle eines Backends anzeigen
clair --list-models ollama
clair --list-models claude
```

### Optionen

| Option | Beschreibung |
|--------|--------------|
| `-p, --prompt` | Prompt / Anweisung |
| `-f, --file` | Datei anhängen (mehrfach möglich) |
| `--url` | URL herunterladen und den Inhalt anhängen (mehrfach möglich; nicht mit `-f` kombinierbar) |
| `-t, --type {image,video,doc}` | Erkannten Inhaltstyp für `--url` überschreiben |
| `-d, --directory` | Jede Datei eines Ordners **rekursiv** verarbeiten, eine Anfrage pro Datei; Dateien mit vorhandener Antwort werden übersprungen |
| `--reprocess` | Mit `-d`: auch Dateien mit vorhandener Antwort erneut verarbeiten, in eine neue nummerierte Datei (siehe unten) |
| `-o, --output [DATEI]` | Antwort in eine Datei schreiben (siehe unten) |
| `-b, --backend` | `ollama`, `llamacpp`, `openai`, `huggingface`, `xai`, `gemini` oder `claude` |
| `-m, --model` | Modellname (Standardwerte: siehe Tabelle oben) |
| `--host` | API-Host (Standard hängt vom Backend ab) |
| `--list-models BACKEND` | Verfügbare Modelle ausgeben und beenden (mit `--host` die dieses Servers) |
| `--no-thinking` | Ein denkendes Modell bitten, ohne Nachdenken zu antworten (Ollama, llama.cpp) |
| `--init-config` | `~/.config/clair/config.toml` mit allen Variablen anlegen, die clair liest, und beenden |
| `--stream` | Antwort während der Erzeugung ausgeben |
| `--extract-text` | PDF/DOCX-Text lokal extrahieren statt Seitenvorschauen zu senden |
| `--max-chars N` | Maximale Zeichen pro Textdatei vor dem Kürzen (Standard 200000) |
| `--video-max-frames N` | Maximale Anzahl Frames pro Video (Standard 8) |
| `--video-width N` | Frames auf diese Breite skalieren, `0` = aus (Standard 640) |
| `--video-mode {frames,native}` | `frames` (Standard, außer bei `llamacpp`) extrahiert Einzelbilder; `native` (Standard bei `llamacpp`) sendet die ganze Videodatei (siehe unten) |
| `--describe-and-combine` | Jedes Bild bzw. jeden Videoframe einzeln beschreiben lassen und die Notizen zu einer Schilderung der Handlung verbinden (siehe unten). Alter Name: `--frame-by-frame` |
| `-v, --verbose` | Mehr Ausgaben (`-v` = INFO, `-vv` = DEBUG) |
| `--debug` | Wie `-vv` |

### Ausgabedateien

Mit `-o` ohne Dateinamen landet die Antwort in `<erste Datei>.txt`, oder in
`response.txt`, wenn nichts angehängt ist. Im Ordnermodus (`-d`) wird jede
Antwort nach `<dateiname>.txt` geschrieben. Zeigt `-o` auf einen Ordner, werden
die Antworten dort unter Beibehaltung der relativen Pfade gespeichert.

Ein erneuter Aufruf mit `-d` verarbeitet nur Dateien ohne Antwort: Existiert
`foto.jpg.txt` und ist nicht leer, wird `foto.jpg` übersprungen. Gespeicherte
Antworten werden nie als Eingabe verwendet. Mit `--reprocess` werden alle Dateien
erneut verarbeitet; vorhandene Antworten bleiben erhalten, die neuen heißen
`foto.jpg-1.txt`, `foto.jpg-2.txt` usw.

```bash
clair -p "Beschreibe das Bild" -d fotos              # nur neue Dateien
clair -p "Beschreibe das Bild" -d fotos --reprocess  # alle Dateien erneut
```

Antworten werden am Namen erkannt: Liegt `<andere Datei>.txt` oder
`<andere Datei>-N.txt` neben `<andere Datei>`, gilt sie als deren Antwort.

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
| `llamacpp` | ✅ als `video_url`-Part, bei diesem Backend **der Standard** (llama-server mit Bildmodell; geprüft mit v1.2.0). `--video-mode frames` sendet stattdessen Einzelbilder |
| `ollama`, `claude` | ❌ diese APIs nehmen nur Bilder an; clair warnt und extrahiert stattdessen Frames |

Beispiel mit einem Qwen-Multimodalmodell auf einem vLLM-Server:

```bash
export OPENAI_API_KEY=dummy   # vLLM akzeptiert jeden Schlüssel
clair -p "Was passiert in diesem Video?" -f clip.mp4 \
  -b openai --host http://mein-vllm-server:8000 -m Qwen/Qwen3-VL-8B-Instruct \
  --video-mode native
```

`--video-mode native` lässt sich nicht mit `--describe-and-combine` kombinieren.

Der alte Optionsname `--frame-by-frame` funktioniert weiter, gibt aber einen
Hinweis aus, dass er veraltet ist.

## Desktop-Fenster für Linux (clair-view)

`clair-view` zeigt in einem Fenster, was clair in einem Bild, Video, PDF oder
DOCX erkennt. Im GNOME-Dateimanager (Nautilus) die Dateien mit Rechtsklick
markieren und **Mit Clair erkennen** wählen oder **Strg+Alt+C** drücken;
außerdem erscheint es unter *Öffnen mit*. Ein Ton und eine Ansage melden, wenn
die Antwort fertig ist (`sound = false` in `view.toml` schaltet den Ton ab). Die
Antwort erscheint in einem Stück, sobald sie vollständig ist, damit Orca sie
flüssig vorliest (`live_answer = true` zeigt sie schon während des Schreibens).
Sie lässt sich kopieren (Strg+Umschalt+C), neben der Datei speichern (Strg+S, gleiche Namen
wie bei `-d`) oder mit anderer Frage neu stellen (Strg+R). Bei mehreren Dateien
wechseln die Pfeiltasten in der Dateiliste direkt die Datei, Strg+Bild ab /
Strg+Bild auf blättert von überall aus durch die Dateien, und Strg+Umschalt+S
speichert alle Antworten auf einmal. Das Fenster ist mit
Tastatur und dem Screenreader Orca bedienbar und folgt der Systemsprache
(Deutsch oder Englisch).

```bash
sudo apt install python3-gi gir1.2-adw-1 python3-nautilus
pipx uninstall clair  # falls eine ältere Version installiert ist
pipx install "clair[all] @ git+https://github.com/kutsenko/clair.git"
clair-view --install   # Menüeintrag, "Öffnen mit", Strg+Alt+C, ~/.config/clair/view.toml
nautilus -q            # Nautilus neu starten
```

Aus dem Dateimanager gestartete Programme lesen `~/.bashrc` nicht. Die
Server-Adresse in `~/.config/clair/view.toml` eintragen
(`host = "http://server:11434"`), oder `OLLAMA_HOST` und die API-Schlüssel in
`~/.config/clair/config.toml` (`--install` legt beide Dateien an).
`thinking = false` in `view.toml` lässt denkende Modelle viel früher antworten;
der Schalter **Gründlich nachdenken** (Strg+T) im Fenster schaltet das
Nachdenken für die nächste Frage wieder ein, etwa nach einer schnellen ersten Antwort.
Bevor Dateien zum ersten Mal an ein
Cloud-Backend gehen, fragt das Fenster nach. `clair-view --uninstall` entfernt
die Menüeinträge. Konzept und Entscheidungen:
[docs/clair-view.md](docs/clair-view.md).

## Entwicklung

```bash
python -m pip install -e ".[all,dev]"  # in einer aktiven virtuellen Umgebung
python -m pytest            # Testsuite ausführen
clair -p "Hallo"  # Smoke-Test (braucht einen erreichbaren Ollama-Server)
```

Formatiert wird mit `black`, gelintet mit `ruff`. Hinweise für Beiträge stehen in
[AGENTS.md](AGENTS.md).

## Lizenz

LGPL v3 – siehe [LICENSE](LICENSE).
