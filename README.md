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

## Schritt 2: Signal-Analyse

```bash
python signal_analyse.py
```

Testet, ob die Speicher-Abweichung vom 5-Jahres-Normalwert und die Heizbedarf-Anomalie
die TTF-Rendite der nächsten 5 bzw. 20 Handelstage vorhersagen, getrennt nach
2018-20, Krise 2021-22 und 2023-heute.

- Signale nutzen nur Daten, die am jeweiligen Tag schon veröffentlicht waren
  (Speicher 2 Tage, Wetter 1 Tag Verzögerung).
- Die Rendite am Tag des Kontraktwechsels (letzter Handelstag des Monats) wird auf 0 gesetzt.
- Ergebnis: Bericht im Terminal, `output/signale.png`, `output/ergebnisse.png`,
  `output/signal_daten.csv`.

## Schritt 3: Trendkontrolle

```bash
python trend_kontrolle.py
```

Prüft, ob das Speicher-Signal mehr aussagt als der bisherige Preistrend (20 / 60 Tage):
partielle Korrelation, Doppelsortierung nach Trend und Speicher, Zufallstest.
Ergebnis: Bericht im Terminal und `output/trendkontrolle.png`.

## Datenquellen

- GIE (Gas Infrastructure Europe) AGSI+: EU-Gasspeicher, täglich ab 2011
- Open-Meteo.com (CC BY 4.0): Tagestemperaturen DE / NL / FR / IT
- Yahoo Finance: TTF=F (Front-Month), täglich ab Dez. 2017
