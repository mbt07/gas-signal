"""
Paper Trading: Speicher-Signal
==============================

Läuft jeden Werktag am Abend (automatisch über GitHub Actions) und
  1. berechnet die aktuelle Speicher-Abweichung vom 5-Jahres-Normalwert,
  2. legt die Position der Regeln fest (siehe paper_trading/REGELN.md),
  3. trägt für frühere Tage nach, ob die Position aufgegangen ist,
  4. schreibt alles ins Journal (paper_trading/journal.csv) und eine
     Übersicht (paper_trading/stand.md).

Zeitlogik (gleich wie im Backtest):
  Signal am Abend von Tag t (Speicherstand bis Gastag t-1)
  -> Einstieg zum Schlusskurs des nächsten Handelstags
  -> Ausstieg zum Schlusskurs des darauffolgenden Handelstags.
  Fällt der Ausstieg auf den letzten Handelstag eines Monats (Kontraktwechsel),
  zählt die Rendite als 0.

Aufruf:
    python paper_trading.py                      # normaler Tageslauf
    python paper_trading.py --datum 2026-11-17   # nur zum Testen: Datum vorgeben
"""

import argparse
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from datencheck import AGSI_URL, TTF_TICKER, get_json
from signal_analyse import NORMAL_YEARS, seasonal_normal

ROOT = Path(__file__).resolve().parent
PT_DIR = ROOT / "paper_trading"
JOURNAL = PT_DIR / "journal.csv"
STAND = PT_DIR / "stand.md"
TZ = ZoneInfo("Europe/Zurich")

MAX_GASDAY_AGE = 5      # ältere Speicherdaten gelten als veraltet -> kein Signal
TREND_WINDOW = 60
PRICE_HISTORY_DAYS = 200

COLUMNS = [
    "signal_datum", "gastag", "speicher_voll", "speicher_normal", "speicher_abweichung",
    "ttf_datum", "ttf_schluss", "trend60",
    "pos_speicher", "pos_trend",
    "einstieg_datum", "ausstieg_datum", "rendite", "wechseltag",
    "ergebnis_speicher", "ergebnis_trend",
]


# ---------------------------------------------------------------------------
# Daten holen
# ---------------------------------------------------------------------------

def _fetch_storage_once(start, end, api_key):
    size, page, rows = 300, 1, []
    while page <= 50:
        params = {"type": "eu", "from": start.isoformat(), "to": end.isoformat(),
                  "size": size, "page": page}
        js = get_json(AGSI_URL, params=params, headers={"x-key": api_key})
        data = js.get("data", []) or []
        rows.extend(data)
        last_page = js.get("last_page")
        # Nicht allein auf "last_page" verlassen: weiterblättern, solange volle Seiten kommen.
        if not data or (last_page and page >= int(last_page) and len(data) < size):
            break
        if last_page and page >= int(last_page) and len(data) == size:
            print(f"  Hinweis: AGSI meldet last_page={last_page}, Seite {page} ist aber voll. Blättere weiter.")
        page += 1
        time.sleep(1.1)
    df = pd.DataFrame(rows)
    if df.empty or "gasDayStart" not in df:
        raise RuntimeError("AGSI lieferte keine verwertbaren Daten.")
    s = pd.Series(pd.to_numeric(df["full"], errors="coerce").values,
                  index=pd.to_datetime(df["gasDayStart"]), name="full")
    return s[~s.index.duplicated()].sort_index()


def fetch_storage(start, end, api_key):
    """EU-Speicherstand (% voll) pro Gastag. Prüft, ob die Historie vollständig ist."""
    need_from = pd.Timestamp(start) + pd.Timedelta(days=60)
    for attempt in range(3):
        s = _fetch_storage_once(start, end, api_key)
        valid = s.dropna()
        span = (f"{valid.index.min():%d.%m.%Y} bis {valid.index.max():%d.%m.%Y}" if len(valid) else "keine Werte")
        print(f"  Speicher: {len(valid)} Gastage geladen ({span})")
        if len(valid) and valid.index.min() <= need_from and len(valid) > 300 * 5:
            return s
        print(f"  Historie unvollständig (Versuch {attempt + 1} von 3), neuer Versuch in 30 Sekunden ...")
        time.sleep(30)
    raise RuntimeError(f"AGSI lieferte nur {len(valid)} Gastage ({span}), "
                       f"gebraucht werden Daten ab {pd.Timestamp(start):%d.%m.%Y}.")


def fetch_ttf(start):
    """TTF-Schlusskurse (Front-Month) ab Startdatum."""
    import yfinance as yf

    last_error = None
    for attempt in range(3):
        try:
            df = yf.download(TTF_TICKER, start=start.isoformat(), progress=False,
                             auto_adjust=False)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                s = df["Close"].dropna()
                return s[s > 0]
            last_error = "leere Antwort"
        except Exception as e:  # Yahoo blockiert Cloud-Server manchmal kurzzeitig
            last_error = e
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Yahoo-Preise nicht verfügbar ({last_error})")


# ---------------------------------------------------------------------------
# Signal und Positionen
# ---------------------------------------------------------------------------

def storage_signal(storage, run_date):
    """Speicher-Abweichung des letzten Gastags vor dem Signaltag."""
    full = storage.asfreq("D")
    normal = seasonal_normal(full)
    dev = (full - normal).dropna()
    usable = dev[dev.index <= run_date - pd.Timedelta(days=1)]
    if usable.empty:
        raise RuntimeError("Kein Normalwert berechenbar (zu wenig Speicherhistorie).")
    gasday = usable.index[-1]
    age = (run_date - gasday).days
    if age > MAX_GASDAY_AGE:
        raise RuntimeError(f"Speicherdaten veraltet: letzter Gastag {gasday:%d.%m.%Y}.")
    return dict(gastag=gasday, speicher_voll=full[gasday],
                speicher_normal=normal[gasday], speicher_abweichung=dev[gasday])


def month_last_flags(dates, today):
    """True = letzter Handelstag des Monats (Kontraktwechsel), None = noch unklar."""
    flags = {}
    for i, d in enumerate(dates):
        if i + 1 < len(dates):
            flags[d] = dates[i + 1].to_period("M") != d.to_period("M")
        elif today > d.to_period("M").end_time.normalize():
            flags[d] = True
        else:
            flags[d] = None
    return flags


def trend_signal(prices, run_date, today):
    """Trend der letzten 60 Handelstage bis zum Schluss am Signaltag, ohne Wechselsprünge."""
    p = prices[prices.index <= run_date]
    if len(p) < TREND_WINDOW + 1:
        raise RuntimeError("Zu wenig Preishistorie für den Trend.")
    flags = month_last_flags(list(p.index), today)
    r = np.log(p).diff().dropna()
    is_roll = np.array([bool(flags.get(d)) for d in r.index])
    r_adj = r.where(~is_roll, 0.0)
    return dict(ttf_datum=p.index[-1], ttf_schluss=p.iloc[-1],
                trend60=r_adj.iloc[-TREND_WINDOW:].sum())


def position(value, sign):
    if pd.isna(value) or value == 0:
        return 0
    return int(sign * np.sign(value))


# ---------------------------------------------------------------------------
# Journal
# ---------------------------------------------------------------------------

TEXT_COLUMNS = ["signal_datum", "gastag", "ttf_datum", "einstieg_datum",
                "ausstieg_datum", "wechseltag"]


def as_text(journal):
    """Datums- und Textspalten als Text führen (sonst macht pandas Zahlen daraus)."""
    for c in TEXT_COLUMNS:
        journal[c] = journal[c].astype("object")
    return journal


def load_journal():
    if JOURNAL.exists():
        j = pd.read_csv(JOURNAL, dtype={c: "object" for c in TEXT_COLUMNS})
        for c in COLUMNS:
            if c not in j:
                j[c] = np.nan
        return as_text(j[COLUMNS])
    return as_text(pd.DataFrame(columns=COLUMNS))


def fill_results(journal, prices, today):
    """Trägt Rendite und Ergebnis nach, sobald Ein- und Ausstiegskurs feststehen."""
    dates = list(prices.index)
    flags = month_last_flags(dates, today)
    filled = 0
    for i, row in journal.iterrows():
        if pd.notna(row["rendite"]):
            continue
        sig = pd.Timestamp(row["signal_datum"])
        after = [d for d in dates if d > sig]
        if len(after) < 2:
            continue
        entry, exit_ = after[0], after[1]
        roll = flags.get(exit_)
        if roll is None:
            continue  # Monat noch nicht vorbei, Wechseltag unklar
        ret = 0.0 if roll else float(np.log(prices[exit_] / prices[entry]))
        journal.loc[i, ["einstieg_datum", "ausstieg_datum"]] = [
            entry.date().isoformat(), exit_.date().isoformat()]
        journal.loc[i, "rendite"] = ret
        journal.loc[i, "wechseltag"] = "ja" if roll else "nein"
        for col in ("speicher", "trend"):
            pos = row[f"pos_{col}"]
            journal.loc[i, f"ergebnis_{col}"] = ret * pos if pd.notna(pos) else np.nan
        filled += 1
    return journal, filled


def write_stand(journal, today):
    done = journal.dropna(subset=["rendite"])
    lines = [
        "# Paper Trading: Stand",
        "",
        f"Letzte Aktualisierung: {today:%d.%m.%Y}  ",
        f"Signale im Journal: {len(journal)}, davon ausgewertet: {len(done)}",
        "",
        "Regeln und Auswertungsplan: siehe [REGELN.md](REGELN.md)",
        "",
    ]
    if len(journal):
        last = journal.iloc[-1]
        txt = {1: "LONG", -1: "SHORT", 0: "keine"}
        lines += [
            "## Aktuelle Positionen",
            "",
            f"- Signal vom {pd.Timestamp(last['signal_datum']):%d.%m.%Y}, "
            f"Speicherstand Gastag {pd.Timestamp(last['gastag']):%d.%m.%Y}: "
            f"{last['speicher_voll']:.1f} % (Normal {last['speicher_normal']:.1f} %, "
            f"Abweichung {last['speicher_abweichung']:+.1f} Pp.)",
            f"- Speicher-Regel: **{txt.get(int(last['pos_speicher']), '?')}**",
            f"- Trend-Regel (Vergleich): "
            f"**{txt.get(int(last['pos_trend']), '?') if pd.notna(last['pos_trend']) else 'k. A.'}**",
            "",
        ]
    if len(done):
        lines += ["## Ergebnis seit Start (ohne Kosten)", "",
                  "| Regel | Tage | Rendite kumuliert | Trefferquote |",
                  "|---|---:|---:|---:|"]
        for col, label in [("ergebnis_speicher", "Speicher"),
                           ("ergebnis_trend", "Trend 60 (Vergleich)"),
                           ("rendite", "Immer long (Vergleich)")]:
            x = done[col].dropna()
            active = x[x != 0]
            hit = f"{(active > 0).mean():.0%}" if len(active) else "-"
            lines.append(f"| {label} | {len(x)} | {np.expm1(x.sum()):+.1%} | {hit} |")
        lines += ["", "Hinweis: Aussagekräftig wird das frühestens nach 6 bis 12 Monaten.", ""]
    lines += ["## Letzte 10 Einträge", "",
              "| Signal | Speicher-Abw. | Pos. Speicher | Pos. Trend | Rendite | Ergebnis Speicher |",
              "|---|---:|:---:|:---:|---:|---:|"]
    for _, r in journal.tail(10).iloc[::-1].iterrows():
        ret = f"{np.expm1(r['rendite']):+.2%}" if pd.notna(r["rendite"]) else "offen"
        res = f"{np.expm1(r['ergebnis_speicher']):+.2%}" if pd.notna(r["ergebnis_speicher"]) else "offen"
        pt = int(r["pos_trend"]) if pd.notna(r["pos_trend"]) else "-"
        lines.append(f"| {pd.Timestamp(r['signal_datum']):%d.%m.%Y} | "
                     f"{r['speicher_abweichung']:+.1f} | {int(r['pos_speicher']):+d} | "
                     f"{pt if pt == '-' else f'{pt:+d}'} | {ret} | {res} |")
    STAND.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datum", help="Signaldatum vorgeben (nur zum Testen), YYYY-MM-DD")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("AGSI_API_KEY", "").strip()
    now = datetime.now(TZ)
    today = pd.Timestamp(args.datum) if args.datum else pd.Timestamp(now.date())
    run_date = today
    PT_DIR.mkdir(exist_ok=True)

    print(f"\n=== Paper Trading, Signaltag {run_date:%d.%m.%Y} ===")
    journal = load_journal()
    errors = []

    # Preise (für Trend und Auswertung)
    prices = None
    try:
        prices = fetch_ttf((run_date - pd.Timedelta(days=PRICE_HISTORY_DAYS)).date())
        prices = prices[prices.index <= today]
        print(f"  TTF: letzter Kurs {prices.index[-1]:%d.%m.%Y} = {prices.iloc[-1]:.2f} EUR/MWh")
    except Exception as e:
        errors.append(f"Preise: {e}")
        print(f"  WARNUNG Preise: {e}")

    # Neues Signal (nur an Werktagen, nur einmal pro Tag)
    already = (journal["signal_datum"].astype(str) == run_date.date().isoformat()).any()
    if run_date.weekday() >= 5:
        print("  Wochenende: kein neues Signal.")
    elif already:
        print("  Für heute existiert schon ein Signal, es bleibt unverändert.")
    elif not api_key:
        errors.append("AGSI_API_KEY fehlt")
        print("  FEHLER: AGSI_API_KEY fehlt (lokal in .env, auf GitHub als Secret).")
    else:
        try:
            start = (run_date - pd.Timedelta(days=365 * NORMAL_YEARS + 40)).date()
            storage = fetch_storage(start, run_date.date(), api_key)
            sig = storage_signal(storage, run_date)
            row = {c: np.nan for c in COLUMNS}
            row.update(signal_datum=run_date.date().isoformat(),
                       gastag=sig["gastag"].date().isoformat(),
                       speicher_voll=round(sig["speicher_voll"], 2),
                       speicher_normal=round(sig["speicher_normal"], 2),
                       speicher_abweichung=round(sig["speicher_abweichung"], 4),
                       pos_speicher=position(round(sig["speicher_abweichung"], 4), -1))
            if prices is not None:
                try:
                    tr = trend_signal(prices, run_date, today)
                    row.update(ttf_datum=tr["ttf_datum"].date().isoformat(),
                               ttf_schluss=round(tr["ttf_schluss"], 3),
                               trend60=round(tr["trend60"], 6),
                               pos_trend=position(round(tr["trend60"], 6), +1))
                except Exception as e:
                    errors.append(f"Trend: {e}")
            new = as_text(pd.DataFrame([row], columns=COLUMNS))
            journal = as_text(pd.concat([journal, new], ignore_index=True)
                              if len(journal) else new)
            txt = {1: "LONG", -1: "SHORT", 0: "keine Position"}
            print(f"  Speicher Gastag {sig['gastag']:%d.%m.%Y}: {sig['speicher_voll']:.1f} % "
                  f"(Normal {sig['speicher_normal']:.1f} %, Abweichung "
                  f"{sig['speicher_abweichung']:+.1f} Pp.)")
            print(f"  -> Speicher-Regel: {txt[row['pos_speicher']]}")
            if pd.notna(row["pos_trend"]):
                print(f"  -> Trend-Regel (Vergleich): {txt[int(row['pos_trend'])]}")
        except Exception as e:
            errors.append(f"Speicher: {e}")
            print(f"  FEHLER Speicher: {e}")

    # Frühere Signale auswerten
    if prices is not None and len(journal):
        journal, n = fill_results(journal, prices, today)
        print(f"  Ausgewertet: {n} neue Ergebnisse nachgetragen")

    journal.to_csv(JOURNAL, index=False)
    if len(journal):
        write_stand(journal, today)
    print(f"  Journal: {len(journal)} Einträge -> {JOURNAL.relative_to(ROOT)}")

    if errors:
        print("\n  Probleme in diesem Lauf: " + "; ".join(errors))
        sys.exit(1)
    print()


if __name__ == "__main__":
    main()
