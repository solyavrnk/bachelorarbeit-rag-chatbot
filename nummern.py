"""Findet Chunks zu Checkpunkt-Nummern direkt über die Metadaten.

Embeddings erfassen Bedeutung, aber keine exakten Nummern. Deshalb werden
Nummern in der Frage per Regex erkannt und die passenden Chunks als 
zusätzliche Kandidaten für das Reranking geholt:
- „2.3“            → Abschnitt, der mit „2.3 “ beginnt
- „Thema 3“ u. Ä.  → alle Chunks aus Kapitel „3 …“, Einleitung zuerst
"""
import re

NUMMER = re.compile(r"\b\d\.\d{1,2}\b")
KAPITEL = re.compile(r"\b(?:Thema|Themenfeld|Kapitel|Punkt)\s+(\d)\b(?!\.\d)", re.IGNORECASE)
DOKUMENTE = {
    "check_faire_lieferkette": ("lieferkette",),
    "check_betrieblicher_umweltschutz": ("betrieblich", "umweltschutz"),
}


def numbers_treffer(frage, chunks):
    treffer = []
    for nr in NUMMER.findall(frage):
        treffer += [c for c in chunks if c["abschnitt"].startswith(nr + " ")]
    for nr in KAPITEL.findall(frage):
        kapitel = [c for c in chunks if c["kapitel"].startswith(nr + " ")]
        kapitel.sort(key=lambda c: c["abschnitt"] != "")
        treffer += kapitel
    if not treffer:
        return []
    frage_low = frage.lower()
    for datei, woerter in DOKUMENTE.items():
        if all(w in frage_low for w in woerter):
            treffer = [c for c in treffer if c["quelle"].startswith(datei)]
            break
    return treffer