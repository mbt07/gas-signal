# gas-signal

Testet, ob europäische Gasspeicherstände und Wetterdaten ein Signal für den TTF-Gaspreis liefern.
Lern- und Portfolio-Projekt, zunächst nur Analyse und Paper Trading.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # dann AGSI-Key in .env eintragen
```

AGSI-Key: kostenlos registrieren auf https://agsi.gie.eu

## Schritt 1: Datencheck

```bash
python datencheck.py        # erster Lauf lädt alles herunter
python datencheck.py --neu  # erzwingt neuen Download
```

Ergebnis: CSVs in `data/raw/`, Grafik in `output/datencheck.png`, Prüfbericht im Terminal.

## Datenquellen

- GIE (Gas Infrastructure Europe) AGSI+: EU-Gasspeicher, täglich ab 2011
- Open-Meteo.com (CC BY 4.0): Tagestemperaturen DE / NL / FR / IT
- Yahoo Finance: TTF=F (Front-Month), täglich ab Dez. 2017
