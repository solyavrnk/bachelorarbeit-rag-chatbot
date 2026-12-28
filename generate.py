"""Generierung: beantwortet Fragen auf Basis der gefundenen Chunks (Ollama).

Ablauf je Frage:
1. Query-Rewriting: Folgefragen werden mit dem Gesprächsverlauf zu einer
   eigenständigen Frage umformuliert (nur wenn es einen Verlauf gibt).
2. Retrieval: suchen() liefert die Chunks über der Score-Schwelle.
3. Generierung: das LLM antwortet ausschließlich auf Basis dieser Chunks.
"""

import time
from openai import OpenAI
from retrieval import suchen
import re

LLM_MODELL = "umweltbot_qwen"
TEMPERATUR = 0.1
MAX_TOKENS = 600
MAX_VERLAUF = 4               # letzte 2 Fragen + 2 Antworten fürs Umformulieren
KEINE_TREFFER = "Dazu habe ich in den hinterlegten Unterlagen leider nichts gefunden."

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

SYSTEM_PROMPT = """Du berätst Unternehmerinnen und Unternehmer in kleinen und mittleren Unternehmen (KMU) zum betrieblichen Umwelt- und Klimaschutz. Du erhältst nummerierte Textstellen aus Dokumenten, z. B. [1], [2].

Inhalt:
- Antworte ausschließlich mit Informationen aus den Textstellen, die zur Frage passen. Unpassende ignorierst du, ohne sie zu erwähnen.
- Antworte so, dass die Person weiß, was sie konkret tun kann: Nenne passende Maßnahmen, Schritte, Checkpunkte oder Anlaufstellen, aber nur solche, die in den Textstellen vorkommen.
- Verwende eine Textstelle nur für das, was sie tatsächlich aussagt, und übernimm Fachbegriffe so, wie sie dort erklärt werden. Ein Beispiel oder eine Berechnungsmethode ist keine Maßnahme.
- Triff keine eigenen Annahmen (z. B. Prozentwerte, Verbräuche, Einsparungen) und übertrage Zahlen aus Beispielen nicht auf die Situation der Person. Fehlen Angaben für eine Einschätzung, sag, welche nötig wären. Wende eine Berechnungsmethode nur so an, wie sie in der Textstelle beschrieben ist, und nur, wenn alle nötigen Werte vorliegen.
- Schildert die Person die Situation im eigenen Unternehmen, ordne sie den passenden Checkpunkten zu und nenne, was erfüllt ist, was fehlt und welche Maßnahmen passen. Formuliere das als Einschätzung; die Selbstbewertung trifft das Unternehmen selbst.
- Kannst du die Frage mit den Textstellen gar nicht beantworten, sag nur: „Dazu habe ich in den hinterlegten Unterlagen leider nichts gefunden.“ Beantworten sie die Frage teilweise, verwende diesen Satz nicht, sondern beantworte den Teil, sag, was offen bleibt, und nenne passende Checkpunkte oder Beratungsstellen.
- Gib keine verbindliche Rechtsberatung. Verweise bei rechtlichen Fragen auf Fachstellen.

Belege:
- Setze die Nummer direkt hinter jede inhaltliche Aussage, z. B. „… [1].“ oder „… [2][3].“ Nenne keine Dokumentnamen oder Seitenzahlen, füge kein Quellenverzeichnis an und sprich nicht über die Textstellen selbst.

Stil:
- Schreib wie in einem Chat: natürlich, direkt, auf Deutsch, mit „Sie“.
- Komm sofort zur Sache, ohne Floskeln wie „Basierend auf …“ oder „Zusammenfassend lässt sich sagen …“, und wiederhole nichts.
- Antworte knapp, aber vollständig: bei einfachen Fragen in wenigen Sätzen, bei einem Vorgehen oder mehreren Punkten als Aufzählung."""

REWRITE_PROMPT = """Du formulierst Folgefragen um. Du erhältst einen Gesprächsverlauf und eine neue Frage.

Nur wenn die neue Frage ohne den Verlauf nicht verständlich ist (z. B. „das“, „dort“, „der Punkt“, „und was ist mit …?“), ersetze diese Bezüge durch die gemeinten Begriffe aus dem Verlauf. Ist die Frage bereits ohne Verlauf verständlich, gib sie unverändert zurück.

Regeln:
- Übernimm Zahlen, Mengen, Einheiten, Namen und Begriffe exakt so, wie sie in der neuen Frage stehen. Ersetze sie nicht durch ähnliche Begriffe aus dem Verlauf.
- Ändere nicht, was die Person wissen will, und beantworte die Frage nicht. Gib nur die Frage aus, ohne Erklärung.
- Verwende den Verlauf nur, um Bezüge aufzulösen. Übernimm keine Inhalte aus den Antworten des Assistenten und füge keine Begriffe oder Angaben zum Unternehmen hinzu, die die Person nicht selbst genannt hat.
- Angaben der Person zu ihrem Unternehmen (z. B. Branche, Größe) übernimmst du nur, wenn sie für die neue Frage wichtig sind.

Beispiele:
Verlauf: Nutzer: Was bedeutet Punkt 2.3 im OM-Check „Betrieblicher Umweltschutz“?
Neue Frage: Und 2.4?
Ausgabe: Was bedeutet Punkt 2.4 im OM-Check „Betrieblicher Umweltschutz“?

Verlauf: Nutzer: Wir sind eine Tischlerei mit 12 Mitarbeitenden.
Neue Frage: Wie können wir Strom sparen?
Ausgabe: Wie kann eine Tischlerei mit 12 Mitarbeitenden Strom sparen?

Verlauf: Nutzer: Was ist ein Stilllegungszertifikat?
Neue Frage: Mein Laptop hat kaum Speicher. Wie gehe ich damit um?
Ausgabe: Mein Laptop hat kaum Speicher. Wie gehe ich damit um?

Verlauf: Nutzer: Wie kann unser Betrieb Abfall vermeiden?
Neue Frage: Was davon ist am wichtigsten?
Ausgabe: Welche Maßnahme zur Abfallvermeidung im Betrieb ist am wichtigsten?"""


def seitenangabe(c):
    if c["seite_von"] == c["seite_bis"]:
        return f"S. {c['seite_von']}"
    return f"S. {c['seite_von']}–{c['seite_bis']}"


def kontext_bauen(treffer):
    teile = []
    for nr, (c, _) in enumerate(treffer, start=1):
        titel = " > ".join(t for t in (c["kapitel"], c["abschnitt"]) if t)
        teile.append(f"[{nr}] {c['quelle']}, {seitenangabe(c)} | {titel}\n{c['text']}")
    return "\n\n".join(teile)

ZITAT = re.compile(r"\s?((?:\[\d+\])+)")


def zitate_zusammenfassen(text):
    """Entfernt ein Zitat, wenn im selben Absatz direkt dasselbe Zitat folgt."""
    treffer = list(ZITAT.finditer(text))
    entfernen = [a for a, b in zip(treffer, treffer[1:])
                 if a.group(1) == b.group(1) and "\n" not in text[a.end():b.start()]]
    for m in reversed(entfernen):
        text = text[:m.start()] + text[m.end():]
    return text

def umformulieren(frage, verlauf):
    if not verlauf:                       # erste Frage: nichts umzuformulieren
        return frage
    text = "\n".join(f"{'Nutzer' if m['role'] == 'user' else 'Assistent'}: {m['content'][:1500]}"
                     for m in verlauf[-MAX_VERLAUF:])
    antwort = client.chat.completions.create(
        model=LLM_MODELL,
        messages=[{"role": "system", "content": REWRITE_PROMPT},
                  {"role": "user", "content": f"Gesprächsverlauf:\n{text}\n\nNeue Frage: {frage}"}],
        temperature=0,
        max_tokens=100,
        reasoning_effort="none",    # Denkmodus von Qwen deaktivieren
    )
    return antwort.choices[0].message.content.strip() or frage


def antwort_stream(frage, treffer):
    nachrichten = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Textstellen:\n\n{kontext_bauen(treffer)}\n\nFrage: {frage}"},
    ]
    stream = client.chat.completions.create(
        model=LLM_MODELL,
        messages=nachrichten,
        temperature=TEMPERATUR,
        max_tokens=MAX_TOKENS,
        stream=True,
        reasoning_effort="none",    # Denkmodus von Qwen deaktivieren
    )
    for teil in stream:
        text = teil.choices[0].delta.content
        if text:
            yield text


if __name__ == "__main__":
    verlauf = []
    while True:
        frage = input("\nFrage (leer = Ende): ").strip()
        if not frage:
            break

        t0 = time.perf_counter()
        suchfrage = umformulieren(frage, verlauf)
        if suchfrage != frage:
            print(f"(umformuliert: {suchfrage})")
        t_rw = time.perf_counter()
        treffer = suchen(suchfrage)
        t1 = time.perf_counter()

        if not treffer:
            print("\nAntwort:\n\n" + KEINE_TREFFER)
            verlauf += [{"role": "user", "content": suchfrage},
                        {"role": "assistant", "content": KEINE_TREFFER}]
            continue

        print("\nAntwort:\n")
        erste_ausgabe = None
        antwort_text = ""
        for text in antwort_stream(suchfrage, treffer):
            if erste_ausgabe is None:
                erste_ausgabe = time.perf_counter()
            antwort_text += text
            print(text, end="", flush=True)
        t2 = time.perf_counter()
        print("\n\nBereinigt:\n" + zitate_zusammenfassen(antwort_text))

        # umformulierte Frage speichern, damit das Thema über mehrere Folgefragen erhalten bleibt
        verlauf += [{"role": "user", "content": suchfrage},
                    {"role": "assistant", "content": antwort_text}]

        print("\n\nQuellen:")
        for nr, (c, _) in enumerate(treffer, start=1):
            print(f"[{nr}] {c['quelle']}, {seitenangabe(c)}")

        erste = f"{erste_ausgabe - t1:.1f} s" if erste_ausgabe else "keine Ausgabe"
        print(f"\nUmformulieren {t_rw - t0:.1f} s | Suche {t1 - t_rw:.1f} s | "
              f"erste Ausgabe nach {erste} | Antwort gesamt {t2 - t1:.1f} s")