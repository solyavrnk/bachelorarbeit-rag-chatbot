# Umweltschutz-Chatbot

Lokaler RAG-Chatbot (Retrieval-Augmented Generation) für Fragen zum Umwelt- und Klimaschutz in kleinen und mittleren Unternehmen. Die Antworten werden mit einer Chainlit-Oberfläche ausgegeben und ausschließlich auf vorbereiteten Textstellen aus ausgewählten Fachunterlagen erstellt.

Die Anwendung kombiniert einen FAISS-Vektorindex, einen Cross-Encoder für das Re-Ranking und ein lokal über Ollama bereitgestelltes Sprachmodell. Originalquellen werden mit Seitenangaben eingebunden.

## Funktionen

- Beantwortung von Fragen zu betrieblichem Umwelt- und Klimaschutz
- Semantische und nummernbasierte Suche in dokumentierten Fachtexten
- Re-Ranking der Suchtreffer mit einem Cross-Encoder
- Umformulierung von Folgefragen unter Berücksichtigung des Gesprächsverlaufs
- Quellenangaben als anklickbare Buttons mit Seiten- und Abschnittsreferenz
- Anzeige des PDF-Ausschnitts in einer Seitenleiste
- Lokale Protokollierung von Fragen, Treffern, Antworten und Laufzeiten
- Terminalmodus für Retrieval und Antwortgenerierung

## Wissensbasis

Die Dokumente befinden sich im Verzeichnis `data/` und werden in drei Bereiche unterteilt:

- OM-Checks zum betrieblichen Umweltschutz und zur fairen Lieferkette
- Leitfaden und Checklisten zu Klimamanagement und Klimaschutz
- Übersicht der Nachhaltigkeitslandschaft in Berlin

Der Chatbot gibt keine Antwort außerhalb der gefundenen Textstellen aus. Bei zu schwacher Texttreffergenauigkeit verweist er auf das Fehlen einer passenden Quelle.

## Ablauf

1. PDF-Dokumente werden mit `extracting_data.py` in Abschnitte zerlegt.
2. Die Abschnitte werden mit `chunking.py` überlappend in Chunks aufgeteilt.
3. `indexing.py` erzeugt den FAISS-Vektorindex.
4. `retrieval.py` sucht Kandidaten über:
   - Nummerntreffer,
   - Vektorähnlichkeit,
   - Cross-Encoder-Re-Ranking.
5. `generate.py` formuliert Folgefragen um und erzeugt die Antwort über Ollama.
6. `app.py` stellt die Antwort sowie die verknüpften Quellen über Chainlit bereit.

## Voraussetzungen

- Python 3.12
- [Ollama](https://ollama.com/)
- Ausreichend Arbeitsspeicher bzw. VRAM für die lokalen Modelle
- Internetzugang beim ersten Herunterladen der Hugging-Face- und Ollama-Modelle

## Installation

Virtuelle Umgebung erstellen und aktivieren:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Abhängigkeiten installieren:

```powershell
python -m pip install -r requirements.txt
```

Die Datei `requirements.txt` enthält die für die Anwendung geprüften Paketversionen.

## Ollama-Modell einrichten

Ollama starten und das in `Modelfile_qwen` festgelegte Basismodell laden:

```powershell
ollama pull qwen3.5:4b
ollama create umweltbot_qwen -f Modelfile_qwen
```

Das Modell wird standardmäßig unter `http://localhost:11434/v1` verwendet. Mit folgender Prüfung sollte das Modell aufgelistet werden:

```powershell
ollama list
```

## Wissensbasis erzeugen

Die vorbereiteten Daten, Chunks und der Index sind bereits im Repository enthalten. Nach Änderungen der PDFs kann die Wissensbasis vollständig neu aufgebaut werden:

```powershell
python extracting_data.py
python chunking.py
python indexing.py
```

Dadurch werden neu erzeugt bzw. überschrieben:

- `extracted_data.json`
- `chunks.json`
- `index/snowflake-arctic-embed-l-v2.0_abschnitte/faiss.index`

Beim ersten Aufbau lädt Sentence Transformers die Embedding- und Re-Ranking-Modelle:

- Embedding: `Snowflake/snowflake-arctic-embed-l-v2.0`
- Re-Ranking: `BAAI/bge-reranker-v2-m3`

## Anwendung starten

Ollama muss laufen. Anschließend kann die Chainlit-Weboberfläche gestartet werden:

```powershell
chainlit run app.py
```

Standardmäßig ist die Anwendung unter `http://localhost:8000` erreichbar.

Für einen einfachen Textmodus steht zusätzlich bereit:

```powershell
python generate.py
```

Die Suche kann unabhängig vom Sprachmodell getestet werden:

```powershell
python retrieval.py
```

## Retrieval evaluieren

Das technische Retrieval wird gegen `technische_evaluation.json` bewertet:

```powershell
python evaluation_retrieval.py
```

Die Auswertung wird gespeichert unter:

- `ergebnisse/retrieval_details.json`
- `ergebnisse/retrieval_zusammenfassung.txt`

Weitere Dateien in `ergebnisse/nutzerstudie/` dokumentieren Auswertungen der Bachelorarbeit.

## Projektstruktur

```text
app.py                         Chainlit-Chatoberfläche
generate.py                    Ollama-Generierung und Query-Rewriting
retrieval.py                   FAISS-Suche, Re-Ranking und Chunk-Auswahl
rerank.py                      Cross-Encoder-Re-Ranking
indexing.py                    Aufbau des FAISS-Index
chunking.py                    Aufteilung der extrahierten Abschnitte
extracting_data.py             PDF-Extraktion und Strukturierung
evaluation_retrieval.py        Technische Retrieval-Evaluation
Modelfile_qwen                 Ollama-Modellkonfiguration
chainlit.md                    Informationen im Chat
.chainlit/config.toml           Chainlit-Konfiguration
data/                           Eingangs-PDFs
chunks.json                    Aufbereitete Text-Chunks
extracted_data.json            Extrahierte Dokumentabschnitte
index/                         FAISS-Index
public/                        CSS und Chainlit-Assets
logs/chatlog.jsonl             Lokale Sitzungsprotokolle
ergebnisse/                    Evaluationsdaten
```

## Datenschutz und Grenzen

- Die Anwendung läuft mit lokalen Modellen und einer lokalen Wissensbasis.
- Chatverläufe werden während der Sitzung im Browser und lokal bei Bedarf in `logs/chatlog.jsonl` protokolliert.
- Personenbezogene Daten sollten nicht eingegeben werden.
- Das System kann dennoch fehlerhafte oder unvollständige Aussagen erzeugen.
- Antworten dienen nicht als Rechtsberatung. Wichtige Angaben sollten anhand der eingeblendeten Originalquellen geprüft werden.
