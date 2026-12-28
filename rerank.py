"""Reranking: sortiert die FAISS-Treffer mit einem Cross-Encoder neu.

Der Cross-Encoder liest Frage und Chunk zusammen und vergibt einen
Relevanz-Score. 
"""

from sentence_transformers import CrossEncoder

RERANKER = "BAAI/bge-reranker-v2-m3"

def lade_reranker(geraet="cpu"):
    return CrossEncoder(RERANKER, max_length=512, device=geraet)

def text_mit_kontext(chunk):
    kontext = " > ".join(t for t in (chunk["kapitel"], chunk["abschnitt"]) if t)
    return f"{kontext}\n{chunk['text']}" if kontext else chunk["text"]

def neu_sortieren(reranker, frage, chunks, top_n):
    paare = [(frage, text_mit_kontext(c)) for c in chunks]
    scores = reranker.predict(paare, batch_size=len(paare))
    reihenfolge = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [(chunks[i], float(scores[i])) for i in reihenfolge[:top_n]]