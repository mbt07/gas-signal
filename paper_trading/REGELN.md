# Paper Trading: vorab festgelegte Regeln

Festgelegt am **17.11.2026**, bevor das erste Live-Signal berechnet wurde.
Diese Regeln werden während des Tests nicht verändert. Wird eine Regel doch
angepasst, beginnt ein neuer Test mit eigenem Startdatum, und die bisherigen
Ergebnisse bleiben unverändert im Journal.

## Hintergrund

Im Backtest 2018-2026 hing die Abweichung der EU-Gasspeicher vom
5-Jahres-Normalwert negativ mit der TTF-Rendite der folgenden Tage zusammen,
auch nach Kontrolle des Preistrends (5 Tage: rho -0.16, p = 0.01).
Die Handelsregel unten wurde erst nach Ansicht dieser Daten formuliert.
Deshalb braucht es diesen Test mit Daten, die zum Zeitpunkt der Festlegung
noch nicht existierten.

## Regeln

**Speicher-Regel (wird getestet)**
- Signal: EU-Speicherstand (GIE AGSI+) des letzten verfügbaren Gastags vor dem
  Signaltag minus Durchschnitt desselben Kalendertags der letzten 5 Jahre.
- Abweichung unter 0 (knapper als normal): **LONG**
- Abweichung über 0 (voller als normal): **SHORT**

**Trend-Regel (nur zum Vergleich)**
- Summe der bereinigten Log-Renditen des TTF Front-Month über die letzten 60 Handelstage.
- Positiv: LONG, negativ: SHORT.

**Immer long (nur zum Vergleich)**

## Ablauf

- Signal jeden Werktag am Abend (GitHub Actions, ca. 21:17 Uhr).
- Einstieg zum Schlusskurs des nächsten Handelstags, Ausstieg einen Handelstag später.
- Fällt der Ausstieg auf den letzten Handelstag eines Monats (Kontraktwechsel bei
  TTF=F), zählt die Rendite als 0.
- Keine Handelskosten, kein Hebel, keine echte Ausführung.

## Auswertungsplan

- **Zwischenstand:** nach 6 Monaten (Mai 2027)
- **Hauptauswertung:** nach 12 Monaten (November 2027)
- **Als bestätigt gilt die Speicher-Regel, wenn** nach 12 Monaten
  1. die kumulierte Rendite positiv ist,
  2. sie besser abschneidet als die Trend-Regel, und
  3. die Trefferquote über 50 % liegt.
- Auch ein negatives Ergebnis wird dokumentiert und gilt als gültiges Resultat.

## Bekannte Grenzen

- Ein Jahr umfasst nur eine Heizsaison. Das Ergebnis bleibt auch dann unsicher.
- Yahoo Finance ist eine inoffizielle Datenquelle, der Wechseltag wird geschätzt.
- Tägliches Umschichten wäre in der Praxis mit Kosten verbunden.
