import json
from pathlib import Path
import faiss
from sentence_transformers import SentenceTransformer
import torch

MODEL_NAME = "Snowflake/snowflake-arctic-embed-l-v2.0"
CHUNKS = Path("chunks.json")
INDEX_DIR = Path("index") / (MODEL_NAME.split("/")[-1]+ "_abschnitte")

chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))

def text_mit_kontext(c):
    kontext = " > ".join(t for t in (c["kapitel"], c["abschnitt"]) if t)
    return f"{kontext}\n{c['text']}" if kontext else c["text"]

texte = [text_mit_kontext(c) for c in chunks]

model = SentenceTransformer(MODEL_NAME, model_kwargs={"dtype": torch.float16})
vektoren = model.encode_document(
    texte,
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True,
)

index = faiss.IndexFlatIP(vektoren.shape[1])
index.add(vektoren)

INDEX_DIR.mkdir(parents=True, exist_ok=True)
faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
print(f"{index.ntotal} Vektoren mit {vektoren.shape[1]} Dimensionen gespeichert in {INDEX_DIR}")