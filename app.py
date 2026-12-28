"""Chainlit-Oberfläche für den Umweltschutz-Chatbot.

Start: chainlit run app.py
Ablauf je Nachricht: Umformulieren → Suche → Antwort (gestreamt) → Quellen → Log
"""

import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

import chainlit as cl
from openai import AsyncOpenAI

from retrieval import suchen, chunks as alle_chunks
from generate import (LLM_MODELL, TEMPERATUR, MAX_TOKENS, SYSTEM_PROMPT, KEINE_TREFFER,
                      kontext_bauen, umformulieren, zitate_zusammenfassen)

DATA_DIR = Path("data")
LOG_DATEI = Path("logs") / "chatlog.jsonl"
LOG_DATEI.parent.mkdir(exist_ok=True)

aclient = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

BEGRUESSUNG = """**Was möchten Sie über Umwelt- und Klimaschutz in Ihrem Betrieb wissen?**

Ich beantworte Ihre Fragen anhand der OM-Checks, der Leitfäden und Checklisten von KliMaWirtschaft sowie einer Übersicht zu Berliner Unterstützungsangeboten. Die verwendeten Quellen finden Sie direkt unter der Antwort.

**Beispielfragen**"""

BEISPIELFRAGEN = [
    "Wie können wir unsere Dienstreisen klimafreundlicher gestalten?",
    "Was bedeutet Punkt 2.3 im OM-Check „Betrieblicher Umweltschutz“?",
    "Wer unterstützt Berliner Unternehmen bei Fragen zur Nachhaltigkeit?",
]

FEHLERTEXT = "Entschuldigung, dabei ist ein Fehler aufgetreten. Bitte versuchen Sie es erneut."
NICHT_ERREICHBAR = ("Der Sprachdienst ist gerade nicht erreichbar oder es ist ein Fehler aufgetreten. "
                    "Bitte versuchen Sie es in einem Moment erneut.")

# Voller Name für die Seitenleiste
DOKUMENTNAMEN = {
    "check_betrieblicher_umweltschutz_A_3_6_web.pdf": "OM-Check „Betrieblicher Umweltschutz“",
    "check_faire_lieferkette_A_3_7_web.pdf": "OM-Check „Faire Lieferkette“",
    "Leitfaden-Klimamanagement-in-Unternehmen.pdf": "Leitfaden „Klimamanagement in Unternehmen“",
    "Übersicht Nachhaltigkeit ZZ Berlin.pdf": "Übersicht „Nachhaltigkeitslandschaft in Berlin“",
}

# Kurzer Name für die Quellen-Buttons
KURZNAMEN = {
    "check_betrieblicher_umweltschutz_A_3_6_web.pdf": "OM-Check Umweltschutz",
    "check_faire_lieferkette_A_3_7_web.pdf": "OM-Check Lieferkette",
    "Leitfaden-Klimamanagement-in-Unternehmen.pdf": "Leitfaden Klimamanagement",
    "Übersicht Nachhaltigkeit ZZ Berlin.pdf": "Nachhaltigkeitslandschaft Berlin",
}

AUFZAEHLUNG = re.compile(r"^(?:[-–>•]\s*)+")


# ---------- Hilfsfunktionen ----------

def pdf_pfad(quelle):
    return next(DATA_DIR.rglob(quelle), None)


def loggen(eintrag):
    with LOG_DATEI.open("a", encoding="utf-8") as f:
        f.write(json.dumps(eintrag, ensure_ascii=False) + "\n")


def dokumentname(c):
    if c["quelle"] in DOKUMENTNAMEN:
        return DOKUMENTNAMEN[c["quelle"]]
    if c["typ"] == "checklisten_klimawirtschaft":
        return f"Checkliste „{c['kapitel']}“"
    return c["quelle"]


def kurzname(c):
    if c["quelle"] in KURZNAMEN:
        return KURZNAMEN[c["quelle"]]
    if c["typ"] == "checklisten_klimawirtschaft":
        return f"Checkliste „{c['kapitel'].split(' – ')[0]}“"   # Untertitel nach „–“ weglassen
    return c["quelle"]


def kuerzen(text, laenge=40):
    """Kürzt lange Abschnittstitel für die Quellen-Buttons auf ganze Wörter."""
    return text if len(text) <= laenge else text[:laenge].rsplit(" ", 1)[0] + " …"


def seiten_und_abschnitt(chunks):
    """Erste Seite, Seitenangabe und Abschnittstitel einer Quelle."""
    von = min(c["seite_von"] for c in chunks)
    bis = max(c["seite_bis"] for c in chunks)
    seiten = f"S. {von}" if von == bis else f"S. {von}–{bis}"
    return von, seiten, chunks[0]["abschnitt"] or chunks[0]["kapitel"]


def lesbar(text):
    """Bereitet Chunk-Text für die Anzeige auf: Layout-Umbrüche entfernen, Aufzählungen behalten."""
    text = re.sub(r"\s+>\s+", "\n> ", text)                 # Aufzählungen mitten in der Zeile trennen
    bloecke = []                                            # (ist_aufzaehlung, text)
    for zeile in (z.strip() for z in text.split("\n")):
        if not zeile:
            bloecke.append((False, ""))                     # Leerzeile = Absatzende
        elif AUFZAEHLUNG.match(zeile):
            bloecke.append((True, AUFZAEHLUNG.sub("", zeile)))
        elif bloecke and bloecke[-1][1]:
            ist_liste, vorher = bloecke[-1]
            bloecke[-1] = (ist_liste, f"{vorher} {zeile}")  # Fortsetzung der vorigen Zeile
        else:
            bloecke.append((False, zeile))
    return "\n".join(f"- {t}" if liste else t for liste, t in bloecke if t)


def markdown_sicher(text):
    """Schützt Doppelpunkte im Wort (z. B. Kolleg:innen), die Chainlit sonst als Befehl liest."""
    return re.sub(r"(?<=\w):(?=\w)", r"\\:", text)


def quellen_gruppieren(text, treffer):
    """Fasst zitierte Chunks aus demselben Abschnitt zu einer Quelle zusammen und nummeriert neu."""
    neu, schluessel, gruppen = {}, {}, []
    for m in re.finditer(r"\[(\d+)\]", text):                      # Reihenfolge des ersten Auftretens
        alt = int(m.group(1))
        if alt in neu or not 1 <= alt <= len(treffer):
            continue
        c, _ = treffer[alt - 1]
        key = (c["quelle"], c["abschnitt"] or c["kapitel"])
        if key not in schluessel:
            gruppen.append([])
            schluessel[key] = len(gruppen)
        neu[alt] = schluessel[key]
        gruppen[neu[alt] - 1].append(c)
    text = re.sub(r"\[(\d+)\]", lambda m: f"[{neu[int(m.group(1))]}]" if int(m.group(1)) in neu else "", text)
    text = re.sub(r"(\[\d+\])(?:\1)+", r"\1", text)                # „[1][1]“ → „[1]“
    return text, [sorted(g, key=lambda c: c["id"]) for g in gruppen]


def quellen_anzeigen(gruppen):
    """Erzeugt pro Quelle einen Button; ein Klick öffnet die Quelle in der Seitenleiste."""
    aktionen = []
    for nr, chunks in enumerate(gruppen, start=1):
        _, seiten, abschnitt = seiten_und_abschnitt(chunks)
        aktionen.append(cl.Action(name="quelle_oeffnen", icon="file-text",
                                  label=f"Quelle {nr}: {kurzname(chunks[0])}, {seiten} – {kuerzen(abschnitt)}",
                                  id=f"quelle-{nr}-{uuid.uuid4().hex[:8]}",
                                  payload={"nr": nr, "ids": [c["id"] for c in chunks]}))
    return aktionen


# ---------- Chainlit: Start, Buttons ----------

@cl.on_chat_start
async def start():
    cl.user_session.set("verlauf", [])
    aktionen = [cl.Action(name="beispielfrage", label=f, payload={"frage": f}, icon="message-circle",
                          id=f"beispiel-{i}-{uuid.uuid4().hex[:8]}")
                for i, f in enumerate(BEISPIELFRAGEN)]
    await cl.Message(content=BEGRUESSUNG, actions=aktionen).send()


@cl.action_callback("beispielfrage")
async def beispielfrage(action: cl.Action):
    frage = action.payload["frage"]
    nachricht = cl.Message(content=frage, type="user_message")   # erscheint wie eine getippte Frage
    await nachricht.send()
    async with cl.Step(name="on_message", type="run", parent_id=nachricht.id):
        await frage_bearbeiten(frage)


@cl.action_callback("quelle_oeffnen")
async def quelle_oeffnen(action: cl.Action):
    nr = action.payload["nr"]
    key = f"{action.forId}-{nr}"
    if cl.user_session.get("seitenleiste_key") == key:      # dieselbe Quelle ist schon offen
        return

    chunks = [alle_chunks[i] for i in action.payload["ids"]]
    c0 = chunks[0]
    von, seiten, abschnitt = seiten_und_abschnitt(chunks)
    inhalt = "\n\n[…]\n\n".join(markdown_sicher(lesbar(c["text"])) for c in chunks)

    titel = f"Quelle {nr}"
    elemente = [cl.Text(name=titel, display="side",
                        content=f"**{dokumentname(c0)}**, {seiten}\n\n**{markdown_sicher(abschnitt)}**\n\n{inhalt}")]
    pfad = pdf_pfad(c0["quelle"])
    if pfad:
        elemente.append(cl.Pdf(name=titel, path=str(pfad), page=von, display="side"))

    alte = cl.user_session.get("seitenleiste", [])
    await cl.ElementSidebar.set_elements(elemente, key=key)  # 1. neue Quelle anzeigen
    for alt in alte:                                           # 2. danach alte Elemente entfernen
        await alt.remove()

    cl.user_session.set("seitenleiste", elemente)
    cl.user_session.set("seitenleiste_key", key)


# ---------- Chainlit: Fragen beantworten ----------

@cl.on_message
async def antworten(message: cl.Message):
    await frage_bearbeiten(message.content.strip())


async def frage_bearbeiten(frage: str):
    """Beantwortet eine Frage; bei Fehlern (z. B. Ollama nicht erreichbar) freundliche Meldung + Log."""
    try:
        await beantworten(frage)
    except Exception as fehler:
        loggen({"zeit": datetime.now().isoformat(timespec="seconds"), "sitzung": cl.context.session.id,
                "frage": frage, "fehler": repr(fehler)})
        await cl.Message(content=NICHT_ERREICHBAR).send()


async def beantworten(frage: str):
    verlauf = cl.user_session.get("verlauf")
    t0 = time.perf_counter()

    # 1. Umformulieren + Suche 
    async with cl.Step(name="Suche in den Dokumenten") as step:
        step.output = "Frage wird vorbereitet …"
        await step.update()
        suchfrage = await cl.make_async(umformulieren)(frage, verlauf)
        t_rw = time.perf_counter()
        hinweis = f"Gesucht nach: {suchfrage}\n" if suchfrage != frage else ""
        step.output = f"{hinweis}Textstellen werden gesucht und bewertet …"
        await step.update()
        treffer = await cl.make_async(suchen)(suchfrage)
        step.output = f"{hinweis}{len(treffer)} Textstellen gefunden"
    t1 = time.perf_counter()

    if not treffer:
        await step.remove()
        await cl.Message(content=KEINE_TREFFER).send()
        verlauf += [{"role": "user", "content": suchfrage}, {"role": "assistant", "content": KEINE_TREFFER}]
        cl.user_session.set("verlauf", verlauf)
        loggen({"zeit": datetime.now().isoformat(timespec="seconds"), "sitzung": cl.context.session.id,
                "modell": LLM_MODELL, "frage": frage, "suchfrage": suchfrage, "treffer": [],
                "antwort_angezeigt": KEINE_TREFFER,
                "zeiten": {"umformulieren": round(t_rw - t0, 2), "suche": round(t1 - t_rw, 2)}})
        return
    
    # 2. Antwort streamen
    msg = cl.Message(content="")
    stream = await aclient.chat.completions.create(
        model=LLM_MODELL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": f"Textstellen:\n\n{kontext_bauen(treffer)}\n\nFrage: {suchfrage}"}],
        temperature=TEMPERATUR,
        max_tokens=MAX_TOKENS,
        stream=True,
        reasoning_effort="none",          # für qwen
    )
    roh, erste_ausgabe = "", None
    async for teil in stream:
        token = teil.choices[0].delta.content
        if token:
            if erste_ausgabe is None:         
                erste_ausgabe = time.perf_counter()
                await step.remove()
            roh += token
            await msg.stream_token(token)
    t2 = time.perf_counter()
    if erste_ausgabe is None:
        await step.remove()

    # 3. Quellen gruppieren, Zitate bereinigen, Quellen-Buttons anhängen
    if roh:
        angezeigt, gruppen = quellen_gruppieren(roh, treffer)
        angezeigt = zitate_zusammenfassen(angezeigt)
    else:
        angezeigt, gruppen = FEHLERTEXT, []

    msg.content = markdown_sicher(angezeigt)
    msg.actions = quellen_anzeigen(gruppen)
    if roh:
        await msg.update()
    else:
        await msg.send()

    # 4. Verlauf (umformulierte Frage) und Log
    verlauf += [{"role": "user", "content": suchfrage}, {"role": "assistant", "content": roh}]
    cl.user_session.set("verlauf", verlauf)

    loggen({
        "zeit": datetime.now().isoformat(timespec="seconds"),
        "sitzung": cl.context.session.id,
        "modell": LLM_MODELL,
        "frage": frage,
        "suchfrage": suchfrage,
        "treffer": [{"id": c["id"], "quelle": c["quelle"], "seite_von": c["seite_von"], "seite_bis": c["seite_bis"],
                     "abschnitt": c["abschnitt"] or c["kapitel"], "score": round(s, 4), "text": c["text"]}
                    for c, s in treffer],
        "antwort_roh": roh,
        "antwort_angezeigt": angezeigt,
        "quellen": [[c["id"] for c in g] for g in gruppen],
        "zeiten": {"umformulieren": round(t_rw - t0, 2), "suche": round(t1 - t_rw, 2),
                   "erste_ausgabe": round(erste_ausgabe - t1, 2) if erste_ausgabe else None,
                   "antwort": round(t2 - t1, 2)},
    })