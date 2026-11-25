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

## Schritt 4: Paper Trading (läuft automatisch)

Jeden Werktag um ca. 21:17 Uhr startet GitHub Actions `paper_trading.py`
(`.github/workflows/paper_trading.yml`). Das Skript berechnet das Speicher-Signal,
legt die Position fest, trägt die Ergebnisse früherer Tage nach und schreibt:

- `paper_trading/journal.csv`: alle Signale und Ergebnisse
- `paper_trading/stand.md`: Übersicht, direkt auf GitHub lesbar
- `paper_trading/REGELN.md`: vorab festgelegte Regeln und Auswertungsplan

Voraussetzung: Secret `AGSI_API_KEY` unter Settings → Secrets and variables → Actions.

## Schritt 5: Dashboard (GitHub Pages)

```bash
python dashboard.py --backtest   # einmalig: Backtest-Ergebnisse nach docs/backtest.json einfrieren
python dashboard.py              # Seite docs/index.html neu bauen (läuft abends automatisch)
```

Die Seite zeigt den Live-Stand des Paper Tradings, die Backtest-Ergebnisse, gescheiterte
Hypothesen, Methode und Grenzen. Grafiken: Chart.js (`docs/assets/chart.umd.min.js`).
Veröffentlicht über Settings → Pages → Branch `main`, Ordner `/docs`.

## Datenquellen

- GIE (Gas Infrastructure Europe) AGSI+: EU-Gasspeicher, täglich ab 2011
- Open-Meteo.com (CC BY 4.0): Tagestemperaturen DE / NL / FR / IT
- Yahoo Finance: TTF=F (Front-Month), täglich ab Dez. 2017
