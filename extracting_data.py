"""Extraktion der Wissensbasis in inhaltliche Abschnitte.

Jedes PDF wird mit pymupdf4llm als Markdown gelesen, bereinigt und über
Seitengrenzen hinweg in Abschnitte (Kapitel/Abschnitt) zerlegt.
Der Dokumenttyp ergibt sich aus dem Unterordner in data/:
  om_checks/                    -> Checkpunkte "1.1 ..." als Abschnitte
  checklisten_klimawirtschaft/  -> Etiketten in Großbuchstaben als Abschnitte
  (direkt in data/)             -> allgemeine Regel über Markdown-Überschriften
"""

import difflib
import json
import re
from pathlib import Path
import pymupdf4llm

DATA_DIR = Path("data")
OUTPUT = Path("extracted_data.json")

# Nur diese PDF-Seiten einlesen (Rest: Selbsterklärung, Impressum usw.)
SEITEN_LIMIT = {
    "check_faire_lieferkette_A_3_7_web.pdf": 17,
    "check_betrieblicher_umweltschutz_A_3_6_web.pdf": 28,
    "Leitfaden-Klimamanagement-in-Unternehmen.pdf": 34,   # ab S. 35: Verzeichnisse, Impressum
}

MD_UEBERSCHRIFT = re.compile(r"^(#{1,6})\s+(.*)$")
NUR_NUMMER = re.compile(r"^\[?(Schritt\s*)?\d+(\.\d*)*\]?$")       # "1", "[5.1]", "[Schritt 2]"
OM_ABSCHNITT = re.compile(r"^(?:[>\-]\s*)+(\d)\.(\d{1,2})\s+(.+)$")    # "> 1.1 Titel"
GROSSBUCHSTABEN = re.compile(r"^[A-ZÄÖÜ][A-ZÄÖÜ0-9 &,\-]{3,}$")     # "KOORDINATION", "ZAHLEN, DATEN, FAKTEN"
ICONS = re.compile("[\ue000-\uf8ff]")

# Wiederkehrende Bausteine, die keinen Inhalt tragen
OM_FORMULAR = [
    r"Erfolgreiche Praxis",
    r"Vergleichen Sie die beschriebene Praxis.*?Handlungsbedarf sehen\.",
    r"Die Beispiele sollen Sie anregen.*?Verantwortungsbereich bezogen werden\.",
    r"Zurzeit kein Handlungsbedarf",
    r"Dringender Handlungsbedarf",
    r"(?m)^[ \t\-#]*Handlungsbedarf[ \t]*($|[ \t]{2,})",   # allein stehende Spaltenüberschrift
    # Beispielformulare auf der Anleitungsseite (S. 8): ausgefüllter Maßnahmenplan und Selbsterklärung
    r"(?m)^#*\s*Hier die\n#*\s*eigenen\n#*\s*Vorhaben.*?(?=- Schritt 3:|^#*\s*Selbst -\n|\Z)",
    r"(?m)^#*\s*Selbst -\n#*\s*e\s?r\s?klärung.*?maximal (?:2|zwei) Jahre\.",
]
CHECKLISTE_IMPRESSUM = ("Der Mittelstand, BVMW", "Vereinsregister", "Text & Redaktion",
                        "klimaschutz-wirtschaft.de", "Finden Sie weitere")
NAVIGATION = re.compile(r"^Zurück zur Übersicht\s*\d*$")


def bereinigen(text: str) -> str:
    # Markdown- und HTML-Markup entfernen
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"</?(u|sup|sub|i|b|em|strong)>", "", text)
    text = text.replace("<br>", "\n")
    text = re.sub(r"(?m)^\|?-{3,}(\|-{3,})*\|?$", "", text)
    text = re.sub(r"(?m)^\||\|$", "", text)
    text = text.replace("|", " ")
    text = text.replace("**", "")

    # Trennstriche, Steuer- und Icon-Zeichen
    text = text.replace("\u00ad\n", "").replace("\u00ad", "")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)
    text = ICONS.sub("", text)
    text = text.replace("Æ", "→ ")                     # Pfeil aus Symbolschrift

    #  Zeilenweise bereinigen
    zeilen = []
    for zeile in text.splitlines():
        zeile = re.sub(r"[ \t]+", " ", zeile.strip())
        if re.fullmatch(r"\d{1,3}", zeile):          # Seitenzahl
            continue
        zeilen.append(zeile)

    # Zusammenfügen
    text = "\n".join(zeilen)
    text = re.sub(r"(\w)-\n([a-zäöüß])", r"\1\2", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def titel_bereinigen(titel: str) -> str:
    titel = re.sub(r"\s+", " ", titel).strip(" >-")
    return titel[:200]


def aehnlich(a: str, b: str) -> bool:
    norm = lambda s: re.sub(r"[^a-zäöüß]", "", re.sub(r"^\d+\s*", "", s.lower()))
    #Faire Lieferkette „3 Menschenrechte achten und sozial engagieren“, „Menschenrechten achten und sozial engagieren“, Tippfehler im PDF
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio() > 0.85 

class Struktur:
    """Erkennt Kapitel und Abschnitt Zeile für Zeile innerhalb eines Dokuments."""

    def __init__(self, typ: str, letzte_abschnitt_seite: int = 0):
        self.typ = typ
        self.letzte_abschnitt_seite = letzte_abschnitt_seite
        self.kapitel = ""
        self.abschnitt = ""
        self.offene_nummer = ""
        self.rest = ""

    def pruefen(self, zeile: str, seite: int) -> str:
        # Gibt 'marke' (neue Gliederung), 'weg' (Zeile verwerfen) oder 'text' zurück.
        md = MD_UEBERSCHRIFT.match(zeile)
        ebene = len(md.group(1)) if md else 0
        titel = titel_bereinigen(md.group(2)) if md else ""

        # Allein stehende Nummer ("[5.1]", "1") mit der nächsten Überschrift verbinden
        if md and NUR_NUMMER.match(titel):
            self.offene_nummer = titel
            return "weg"
        if md and self.offene_nummer and titel:
            titel = f"{self.offene_nummer} {titel}"
            self.offene_nummer = ""

        if self.typ == "om_checks":
            return self._om_check(zeile, md, ebene, titel, seite)
        if self.typ == "checklisten_klimawirtschaft":
            return self._checkliste(zeile)
        return self._allgemein(md, ebene, titel)

    def _om_check(self, zeile, md, ebene, titel, seite):
        ab = OM_ABSCHNITT.match(re.sub(r"^#{1,6}\s+", "", zeile))
        if ab:
            # nur Checkpunkte des aktuellen, nummerierten Kapitels (nicht die Beispielbilder)
            if self.kapitel.startswith(f"{ab.group(1)} "):
                titel_text, _, rest = ab.group(3).partition(" Wir ")
                self.abschnitt = f"{ab.group(1)}.{ab.group(2)} {titel_bereinigen(titel_text)}"
                self.rest = f"Wir {rest}" if rest else "" # Trennung am "wir", da die Überschrift 1.3 falsch erkannt wird
                return "marke"
            return "text"
        if not md or not titel:
            return "text"
        if aehnlich(titel, self.kapitel):                       # Kopfzeile der Folgeseite
            return "weg"
        grenze = 6 if seite > self.letzte_abschnitt_seite else 5
        if ebene > grenze or (titel.endswith(":") and not titel.startswith("Anlage")):
            return "text"
        nr = re.search(r" (\d) ", titel)                        # "Menschenrechte achten 3 und ..."
        if nr and not titel[0].isdigit():
            titel = f"{nr.group(1)} " + titel.replace(nr.group(0), " ", 1)
        self.kapitel, self.abschnitt = titel, ""
        return "marke"

    def _checkliste(self, zeile):
        if any(teil in zeile for teil in CHECKLISTE_IMPRESSUM):
            return "weg"
        if GROSSBUCHSTABEN.match(zeile):
            self.abschnitt = zeile
            return "marke"
        return "text"

    def _allgemein(self, md, ebene, titel):
        if not md:
            return "text"
        if not titel or titel.endswith(":") or ebene > 4:     # Beschriftungen wie "Auf einen Blick:"
            return "text"
        if ebene <= 3:
            self.kapitel, self.abschnitt = titel, ""
        else:
            self.abschnitt = titel
        return "marke"


def checklisten_titel(roh: str) -> str:
    # Titel = fett gedruckte Textteile am Anfang der ersten Seite (Roh-Markdown).
    teile, pos = [], 0
    for fett in re.finditer(r"\*\*(.+?)\*\*", roh):
        zwischen = roh[pos:fett.start()].replace("<br>", "").strip(" |-\n")
        if zwischen:                      # erster nicht fetter Text -> Titel zu Ende
            break
        teile.append(fett.group(1))
        pos = fett.end()
    titel = " ".join(teile)
    return re.sub(r"(\w)- ([a-zäöüß])", r"\1\2", titel)   # "Unter- nehmen" -> "Unternehmen"


def seiten_lesen(pdf_file: Path):
    limit = SEITEN_LIMIT.get(pdf_file.name)
    # use_ocr=False: alle PDFs haben eine Textebene, OCR würde nur Bildtexte hinzufügen
    seiten = pymupdf4llm.to_markdown(
        str(pdf_file), page_chunks=True, use_ocr=False,
        pages=list(range(limit)) if limit else None,
    )
    for nummer, seite in enumerate(seiten, start=1):
        text = bereinigen(seite["text"])
        for muster in OM_FORMULAR:
            text = re.sub(muster, "", text, flags=re.DOTALL)
        zeilen = [z for z in text.splitlines()
                  if not NAVIGATION.match(z)
                  and re.sub(r"[\W_]", "", z) != "Handlungsbedarf"]   # Spaltenüberschrift der Tabelle
        yield nummer, zeilen, seite["text"]


abschnitte = []


def speichern(quelle, typ, kapitel, abschnitt, zeilen_mit_seite):
    zeilen_mit_seite = [(s, z) for s, z in zeilen_mit_seite if z.strip()]
    if not zeilen_mit_seite:
        return
    text, seitenwechsel = "", []
    for seite, zeile in zeilen_mit_seite:
        if not seitenwechsel or seitenwechsel[-1][1] != seite:
            seitenwechsel.append([len(text), seite])        # Zeichenposition, ab der Seite x beginnt
        text += zeile + "\n"
    abschnitte.append({
        "quelle": quelle,
        "typ": typ,
        "kapitel": kapitel,
        "abschnitt": abschnitt,
        "seite_von": zeilen_mit_seite[0][0],
        "seite_bis": zeilen_mit_seite[-1][0],
        "seitenwechsel": seitenwechsel,
        "text": text.strip(),
    })


for pdf_file in sorted(DATA_DIR.rglob("*.pdf")):
    typ = pdf_file.parent.name if pdf_file.parent != DATA_DIR else "allgemein"
    seiten = list(seiten_lesen(pdf_file))

    # letzte Seite mit nummeriertem Checkpunkt (danach folgen Anhänge)
    letzte = max((n for n, zeilen, _ in seiten for z in zeilen
                  if OM_ABSCHNITT.match(re.sub(r"^#{1,6}\s+", "", z))), default=0)
    struktur = Struktur(typ, letzte)
    if typ == "checklisten_klimawirtschaft":
        struktur.kapitel = checklisten_titel(seiten[0][2])

    puffer = []
    for nummer, zeilen, _ in seiten:
        for zeile in zeilen:
            vorher = (struktur.kapitel, struktur.abschnitt)
            ergebnis = struktur.pruefen(zeile, nummer)
            if ergebnis == "marke":
                speichern(pdf_file.name, typ, *vorher, puffer)
                puffer = []
                if struktur.rest:                          # Text hinter der Überschrift behalten
                    puffer.append((nummer, struktur.rest))
                    struktur.rest = ""
            elif ergebnis == "text":
                puffer.append((nummer, re.sub(r"^#{1,6}\s+", "", zeile)))
    speichern(pdf_file.name, typ, struktur.kapitel, struktur.abschnitt, puffer)
    print(f"{typ:<30} {pdf_file.name}: {len(seiten)} Seiten")

OUTPUT.write_text(json.dumps(abschnitte, ensure_ascii=False, indent=2), encoding="utf-8")
laengen = [len(a["text"]) for a in abschnitte]
print(f"\n{len(abschnitte)} Abschnitte gespeichert in {OUTPUT}")
print(f"Länge: min {min(laengen)}, max {max(laengen)}, Schnitt {sum(laengen) // len(laengen)}")
