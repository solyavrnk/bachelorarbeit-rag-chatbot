"""Technische Evaluation des Retrievals (Abschnitt 6.1).

Für jede Testfrage wird die Rangfolge nach dem Reranking und die an das
Sprachmodell übergebene Auswahl gegen den Goldstandard (chunk_ids) geprüft.

Beantwortbare Fragen:  Hit@1, MRR, Trefferquote, Precision, Recall
Unbeantwortbare Fragen: Liegt der höchste Score unter dem Mindestscore
                        (keine Chunks übergeben)?

Aufruf:  python evaluation_retrieval.py
Ausgabe: Zusammenfassung im Terminal sowie
         ergebnisse/retrieval_details.json (alle Einzelwerte je Frage)
         ergebnisse/retrieval_zusammenfassung.txt
"""

import json
import time
from collections import defaultdict
from pathlib import Path

TESTFRAGEN = Path("technische_evaluation.json")
AUSGABE = Path("ergebnisse")


def relevante_ids(frage):
    """Goldstandard: alle erwarteten Chunk-IDs einer Frage."""
    return {i for e in frage["erwartet"] for i in e.get("chunk_ids", [])}


def bewerten(frage, bewertet, auswahl, min_score):
    """Berechnet die Kennzahlen für eine Frage."""
    relevant = relevante_ids(frage)
    rang_ids = [c["id"] for c, _ in bewertet]
    auswahl_ids = [c["id"] for c, _ in auswahl]
    bester_score = bewertet[0][1] if bewertet else 0.0

    ergebnis = {
        "id": frage["id"],
        "typ": frage["typ"],
        "frage": frage["frage"],
        "bester_score": round(bester_score, 4),
        "anzahl_ausgewaehlt": len(auswahl_ids),
        "auswahl": [{"id": c["id"], "score": round(s, 4), "quelle": c["quelle"],
                     "abschnitt": c["abschnitt"] or c["kapitel"],
                     "relevant": c["id"] in relevant} for c, s in auswahl],
    }

    if not relevant:                                   # unbeantwortbare Frage
        ergebnis["beantwortbar"] = False
        ergebnis["korrekt_abgelehnt"] = bester_score < min_score
        return ergebnis

    erster_rang = next((r for r, i in enumerate(rang_ids, start=1) if i in relevant), None)

    # Platz, Score und Übergabe jedes relevanten Chunks (None = nicht unter den Kandidaten)
    position = {c["id"]: (r, s) for r, (c, s) in enumerate(bewertet, start=1)}
    relevante_chunks = [{"id": i,
                         "rang": position[i][0] if i in position else None,
                         "score": round(position[i][1], 4) if i in position else None,
                         "uebergeben": i in auswahl_ids}
                        for i in sorted(relevant)]
    treffer = [i for i in auswahl_ids if i in relevant]

    ergebnis.update({
        "beantwortbar": True,
        "relevant": sorted(relevant),
        "rang_erster_relevanter": erster_rang,               # None = nicht unter den Kandidaten
        "hit1": int(erster_rang == 1),
        "rr": 1 / erster_rang if erster_rang else 0.0,
        "treffer": int(bool(treffer)),
        "precision": len(treffer) / len(auswahl_ids) if auswahl_ids else 0.0,
        "recall": len(treffer) / len(relevant),               # leere Auswahl -> 0
        "relevant_unter_kandidaten": len(relevant & set(rang_ids)),
        "relevante_chunks": relevante_chunks,
    })
    return ergebnis


def mittel(werte):
    return sum(werte) / len(werte) if werte else 0.0


def zusammenfassen(ergebnisse):
    beantwortbar = [e for e in ergebnisse if e["beantwortbar"]]
    unbeantwortbar = [e for e in ergebnisse if not e["beantwortbar"]]

    def kennzahlen(gruppe):
        return {
            "n": len(gruppe),
            "hit1": mittel([e["hit1"] for e in gruppe]),
            "mrr": mittel([e["rr"] for e in gruppe]),
            "trefferquote": mittel([e["treffer"] for e in gruppe]),
            "precision": mittel([e["precision"] for e in gruppe]),
            "recall": mittel([e["recall"] for e in gruppe]),
            "chunks_im_mittel": mittel([e["anzahl_ausgewaehlt"] for e in gruppe]),
        }

    nach_typ = defaultdict(list)
    for e in beantwortbar:
        nach_typ[e["typ"]].append(e)

    return {
        "gesamt": kennzahlen(beantwortbar),
        "nach_typ": {t: kennzahlen(g) for t, g in nach_typ.items()},
        "unbeantwortbar": {
            "n": len(unbeantwortbar),
            "korrekt_abgelehnt": sum(e["korrekt_abgelehnt"] for e in unbeantwortbar),
            "fragen": [{"id": e["id"], "typ": e["typ"], "bester_score": e["bester_score"],
                        "korrekt_abgelehnt": e["korrekt_abgelehnt"]} for e in unbeantwortbar],
        },
        "nicht_unter_kandidaten": [e["id"] for e in beantwortbar
                                   if e["relevant_unter_kandidaten"] == 0],
    }


def als_text(z):
    p = lambda x: f"{100 * x:5.1f} %"
    zeilen = ["Technische Evaluation des Retrievals", ""]
    kopf = f"{'Typ':<20}{'n':>3}  {'Hit@1':>8}{'MRR':>7}  {'Treffer':>8}{'Prec.':>9}{'Recall':>9}  {'Ø Chunks':>8}"

    def zeile(name, k):
        return (f"{name:<20}{k['n']:>3}  {p(k['hit1']):>8}{k['mrr']:>7.3f}  "
                f"{p(k['trefferquote']):>8}{p(k['precision']):>9}{p(k['recall']):>9}  {k['chunks_im_mittel']:>8.1f}")

    zeilen += [kopf, "-" * len(kopf)]
    for typ, k in sorted(z["nach_typ"].items()):
        zeilen.append(zeile(typ, k))
    zeilen += ["-" * len(kopf), zeile("gesamt", z["gesamt"]), ""]

    u = z["unbeantwortbar"]
    zeilen.append(f"Unbeantwortbare Fragen: {u['korrekt_abgelehnt']} von {u['n']} korrekt abgelehnt")
    for f in u["fragen"]:
        zeilen.append(f"  Frage {f['id']} ({f['typ']}): bester Score {f['bester_score']:.4f} "
                      f"-> {'abgelehnt' if f['korrekt_abgelehnt'] else 'Chunks übergeben'}")
    zeilen.append("")
    zeilen.append("Kein relevanter Chunk unter den Kandidaten (Vektor-/Nummernsuche): "
                  + (", ".join(map(str, z["nicht_unter_kandidaten"])) or "keine"))
    return "\n".join(zeilen)


def main():
    import retrieval                                    # lädt Index und Modelle einmalig

    fragen = json.loads(TESTFRAGEN.read_text(encoding="utf-8"))
    ergebnisse = []
    for nr, frage in enumerate(fragen, start=1):
        t0 = time.perf_counter()
        bewertet = retrieval.rangfolge(frage["frage"])
        auswahl = retrieval.auswaehlen(bewertet)
        e = bewerten(frage, bewertet, auswahl, retrieval.MIN_SCORE)
        e["dauer_s"] = round(time.perf_counter() - t0, 2)
        ergebnisse.append(e)
        print(f"[{nr:2}/{len(fragen)}] Frage {frage['id']:>2} ({frage['typ']}) "
              f"– {e['anzahl_ausgewaehlt']} Chunks, {e['dauer_s']} s")

    z = zusammenfassen(ergebnisse)
    text = als_text(z)
    print("\n" + text)

    AUSGABE.mkdir(exist_ok=True)
    (AUSGABE / "retrieval_details.json").write_text(
        json.dumps({"zusammenfassung": z, "fragen": ergebnisse}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (AUSGABE / "retrieval_zusammenfassung.txt").write_text(text, encoding="utf-8")
    print(f"\nGespeichert in {AUSGABE}/")


if __name__ == "__main__":
    main()
