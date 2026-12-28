import os
os.environ["HF_HUB_OFFLINE"] = "1"

import json
from pathlib import Path
import faiss
from sentence_transformers import SentenceTransformer
from rerank import lade_reranker, neu_sortieren
from nummern import numbers_treffer

MODEL_NAME = "Snowflake/snowflake-arctic-embed-l-v2.0"
CHUNKS = Path("chunks.json")
INDEX_DIR = Path("index") / (MODEL_NAME.split("/")[-1] + "_abschnitte")
KANDIDATEN = 20   # Kandidaten aus der Vektorsuche
ANTEIL = 0.15       # min 15% des besten Scores erreichen 
MIN_SCORE = 0.001   #  Score darunter passt nichts zur Frage 
MAX_CHUNKS = 8     # Obergrenze fürs Kontextfenster
DEBUG = False      # True: alle Kandidaten mit Score im Terminal ausgeben

GERAET_EMBEDDING = "cpu" # "cpu" oder "cuda" (GPU)
GERAET_RERANKER = "cpu"

chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
model = SentenceTransformer(MODEL_NAME, device=GERAET_EMBEDDING)
reranker = lade_reranker(GERAET_RERANKER)
print("Embedding auf:", model.device, "| Reranker auf:", reranker.device)


def auswaehlen(bewertet):
    """Behält alle Chunks, deren Score nah genug am besten Score liegt."""
    if DEBUG:
        for c, s in bewertet:
            print(f"{c['id']} | {s:.4f} | {c['abschnitt']}")
    if not bewertet or bewertet[0][1] < MIN_SCORE:
        return []
    grenze = ANTEIL * bewertet[0][1]
    return [(c, s) for c, s in bewertet if s >= grenze][:MAX_CHUNKS]


def rangfolge(frage: str):
    """Alle Kandidaten (Nummernsuche + Vektorsuche), absteigend nach Reranking-Score."""
    direkt = numbers_treffer(frage, chunks)[:10]     # höchstens 10 zusätzliche Kandidaten
    ids_direkt = {c["id"] for c in direkt}

    vektor = model.encode_query([frage], normalize_embeddings=True)
    _, ids = index.search(vektor, KANDIDATEN)
    kandidaten = direkt + [chunks[i] for i in ids[0] if chunks[i]["id"] not in ids_direkt]

    return neu_sortieren(reranker, frage, kandidaten, top_n=len(kandidaten))


def suchen(frage: str):
    return auswaehlen(rangfolge(frage))


if __name__ == "__main__":
    while True:
        frage = input("\nFrage (enter = beenden): ").strip()
        if not frage:
            break
        for rang, (chunk, score) in enumerate(suchen(frage), start=1):
            kontext = " > ".join(t for t in (chunk["kapitel"], chunk["abschnitt"]) if t)
            seiten = (f"S. {chunk['seite_von']}" if chunk["seite_von"] == chunk["seite_bis"]
                      else f"S. {chunk['seite_von']}–{chunk['seite_bis']}")
            print(f"\n#{rang} | Score {score:.3f} | {chunk['quelle']} {seiten} | {kontext}")
            print(chunk["text"])