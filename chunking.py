"""Zerlegt die Abschnitte aus extracted_data.json in Chunks.

Kurze Abschnitte (z. B. ein Checklistenpunkt) bleiben ein einziger Chunk,
längere werden mit Überlappung geteilt. Für jeden Chunk wird der genaue
Seitenbereich aus den Seitenwechseln des Abschnitts bestimmt.
"""
import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

INPUT = Path("extracted_data.json")
OUTPUT = Path("chunks.json")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n", ". ", " ", ""],
)


def seite_an(position, seitenwechsel):
    """Seite, auf der die Zeichenposition im Abschnittstext liegt."""
    seite = seitenwechsel[0][1]
    for start, s in seitenwechsel:
        if start <= position:
            seite = s
    return seite


abschnitte = json.loads(INPUT.read_text(encoding="utf-8"))
chunks = []

for a in abschnitte:
    suche_ab = 0
    for teil in splitter.split_text(a["text"]):
        start = a["text"].find(teil, suche_ab)
        if start == -1:
            raise ValueError(f"Chunk konnte nicht gefunden werden: {teil[:50]}")
        suche_ab = start + 1
        chunks.append({
            "id": len(chunks),
            "quelle": a["quelle"],
            "typ": a["typ"],
            "kapitel": a["kapitel"],
            "abschnitt": a["abschnitt"],
            "seite_von": seite_an(start, a["seitenwechsel"]),
            "seite_bis": seite_an(start + len(teil) - 1, a["seitenwechsel"]),
            "text": teil,
        })

OUTPUT.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

laengen = [len(c["text"]) for c in chunks]
ganz = sum(1 for a in abschnitte if len(a["text"]) <= CHUNK_SIZE)
print(f"{len(abschnitte)} Abschnitte -> {len(chunks)} Chunks "
      f"({ganz} Abschnitte passen vollständig in einen Chunk)")
print(f"Länge: min {min(laengen)}, max {max(laengen)}, Schnitt {sum(laengen) // len(laengen)}")
