"""
Datencheck für das Gas-Signal-Projekt
=====================================

Lädt drei Datenquellen, speichert sie als CSV, prüft Historie und Lücken
und zeichnet eine Übersichtsgrafik:

  1. EU-Gasspeicher      – GIE AGSI+ (API-Key nötig, gratis)
  2. Temperaturen         – Open-Meteo Archiv (kein Key nötig)
  3. TTF-Gaspreis         – Yahoo Finance via yfinance, Ticker TTF=F

Aufruf:
    python datencheck.py          # nutzt gespeicherte CSVs, falls vorhanden
    python datencheck.py --neu    # lädt alles frisch herunter

Datenquellen (Quellenangabe ist Pflicht):
    GIE (Gas Infrastructure Europe) AGSI+, Open-Meteo.com (CC BY 4.0),
    Yahoo Finance.
"""

import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Einstellungen
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "output"

AGSI_URL = "https://agsi.gie.eu/api"
METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
TTF_TICKER = "TTF=F"

STORAGE_START = "2011-01-01"   # AGSI-Historie beginnt 2011
WEATHER_START = "2011-01-01"   # gleich lang wie Speicher, für Saisonnormalwerte
PRICE_START = "2017-01-01"     # Yahoo hat TTF=F ab ca. Dez. 2017
PLOT_START = "2018-01-01"

# Ein repräsentativer Punkt pro grossem Verbraucherland.
# Später verfeinern (mehrere Städte, nach Gasverbrauch gewichtet).
CITIES = {
    "DE": ("Frankfurt", 50.11, 8.68),
    "NL": ("Amsterdam", 52.37, 4.90),
    "FR": ("Paris", 48.86, 2.35),
    "IT": ("Mailand", 45.46, 9.19),
}

SOURCE_NOTE = "Quellen: GIE AGSI+, Open-Meteo.com (CC BY 4.0), Yahoo Finance"


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

def get_json(url, params=None, headers=None, tries=4):
    """GET-Request mit Wiederholung bei Rate-Limit oder Serverfehler."""
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=60)
        except requests.RequestException as e:
            error = f"Verbindungsfehler: {e}"
        else:
            if r.ok:
                return r.json()
            if r.status_code in (401, 403):
                raise RuntimeError(
                    f"Zugriff verweigert (HTTP {r.status_code}). "
                    "Ist der API-Key in .env korrekt?"
                )
            if 400 <= r.status_code < 500 and r.status_code != 429:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            error = f"HTTP {r.status_code}"
        if attempt == tries:
            raise RuntimeError(f"Abbruch nach {tries} Versuchen ({error})")
        wait = 2 ** attempt
        print(f"    Versuch {attempt} fehlgeschlagen ({error}), warte {wait}s ...")
        time.sleep(wait)


def heating_degree_days(temp):
    """Heizgradtage nach Eurostat: 18 - T, wenn T <= 15 °C, sonst 0."""
    return (18 - temp).where(temp <= 15, 0.0)


# ---------------------------------------------------------------------------
# 1. Gasspeicher (AGSI+)
# ---------------------------------------------------------------------------

def fetch_agsi(api_key, area="eu"):
    """Tägliche Speicherdaten für die EU (area='eu') oder ein Land (z. B. 'DE')."""
    params = {
        "from": STORAGE_START,
        "to": date.today().isoformat(),
        "size": 300,
        "page": 1,
    }
    if area.lower() == "eu":
        params["type"] = "eu"
    else:
        params["country"] = area.upper()

    rows = []
    while True:
        js = get_json(AGSI_URL, params=params, headers={"x-key": api_key})
        rows.extend(js.get("data", []))
        last_page = int(js.get("last_page", 1) or 1)
        print(f"    AGSI {area.upper()}: Seite {params['page']}/{last_page}")
        if params["page"] >= last_page:
            break
        params["page"] += 1
        time.sleep(1.1)  # höflich bleiben, Rate-Limit vermeiden

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"AGSI lieferte keine Daten für {area}.")
    if "gasDayStart" not in df.columns:
        raise RuntimeError(f"Unerwartetes AGSI-Format. Spalten: {list(df.columns)}")

    cols = ["gasDayStart", "gasInStorage", "full", "trend",
            "injection", "withdrawal", "workingGasVolume"]
    df = df[[c for c in cols if c in df.columns]].rename(columns={"gasDayStart": "date"})
    df["date"] = pd.to_datetime(df["date"])
    for c in df.columns.drop("date"):
        df[c] = pd.to_numeric(df[c], errors="coerce")  # "-" wird zu NaN
    return df.drop_duplicates("date").sort_values("date").set_index("date")


# ---------------------------------------------------------------------------
# 2. Wetter (Open-Meteo)
# ---------------------------------------------------------------------------

def fetch_weather():
    """Tagesmitteltemperatur pro Stadt plus durchschnittliche Heizgradtage."""
    end = (date.today() - timedelta(days=7)).isoformat()  # Archiv hinkt ein paar Tage
    frames = []
    for code, (name, lat, lon) in CITIES.items():
        print(f"    Open-Meteo: {name} ({code})")
        js = get_json(METEO_URL, params={
            "latitude": lat,
            "longitude": lon,
            "start_date": WEATHER_START,
            "end_date": end,
            "daily": "temperature_2m_mean",
            "timezone": "Europe/Berlin",
        })
        daily = js["daily"]
        frames.append(pd.Series(
            daily["temperature_2m_mean"],
            index=pd.to_datetime(daily["time"]),
            name=f"t_{code}",
            dtype="float64",
        ))
        time.sleep(1)

    df = pd.concat(frames, axis=1)
    df.index.name = "date"
    temp_cols = [c for c in df.columns if c.startswith("t_")]
    df["t_mean"] = df[temp_cols].mean(axis=1)
    df["hdd_mean"] = pd.concat(
        [heating_degree_days(df[c]) for c in temp_cols], axis=1
    ).mean(axis=1)
    return df


# ---------------------------------------------------------------------------
# 3. TTF-Preis (Yahoo Finance)
# ---------------------------------------------------------------------------

def fetch_ttf():
    """Tägliche TTF-Preise (Front-Month, EUR/MWh)."""
    import yfinance as yf

    print(f"    Yahoo Finance: {TTF_TICKER}")
    df = yf.download(TTF_TICKER, start=PRICE_START, progress=False, auto_adjust=False)
    if df is None or df.empty:
        raise RuntimeError("Yahoo lieferte keine TTF-Daten.")
    if isinstance(df.columns, pd.MultiIndex):  # neuere yfinance-Versionen
        df.columns = df.columns.get_level_values(0)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "date"
    return df[[c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]]


# ---------------------------------------------------------------------------
# Laden mit CSV-Cache
# ---------------------------------------------------------------------------

def load(name, fetch_fn, refresh):
    """Lädt aus data/raw/<name>.csv oder holt frisch und speichert."""
    path = RAW_DIR / f"{name}.csv"
    if path.exists() and not refresh:
        print(f"  {name}: aus Cache ({path.relative_to(ROOT)})")
        return pd.read_csv(path, index_col="date", parse_dates=["date"])
    print(f"  {name}: lade herunter ...")
    df = fetch_fn()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    print(f"  {name}: {len(df)} Zeilen gespeichert -> {path.relative_to(ROOT)}")
    return df


# ---------------------------------------------------------------------------
# Prüfungen
# ---------------------------------------------------------------------------

def check_daily(df, name, col):
    """Für Kalenderreihen (Speicher, Wetter): Zeitraum und fehlende Tage."""
    s = df[col].dropna()
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    missing = full.difference(s.index)
    print(f"\n  {name} [{col}]")
    print(f"    Zeitraum:      {s.index.min():%d.%m.%Y} bis {s.index.max():%d.%m.%Y}")
    print(f"    Werte:         {len(s):,}".replace(",", "'"))
    print(f"    Fehlende Tage: {len(missing)}")
    if len(missing):
        print(f"    Beispiele:     {', '.join(d.strftime('%d.%m.%Y') for d in missing[:5])}")
    print(f"    Min / Max:     {s.min():.2f} / {s.max():.2f}")


def check_prices(df):
    """Für Börsenpreise: Zeitraum, grosse Lücken, auffällige Sprünge."""
    s = df["Close"].dropna()
    print("\n  TTF-Preis [Close]")
    print(f"    Zeitraum:      {s.index.min():%d.%m.%Y} bis {s.index.max():%d.%m.%Y}")
    print(f"    Handelstage:   {len(s):,}".replace(",", "'"))

    gaps = s.index.to_series().diff().dt.days
    big_gaps = gaps[gaps > 4]  # mehr als ein langes Wochenende
    print(f"    Lücken > 4 Tage: {len(big_gaps)}")
    for d, g in big_gaps.head(5).items():
        print(f"      bis {d:%d.%m.%Y}: {int(g)} Tage ohne Kurs")

    if (s <= 0).any():
        print(f"    WARNUNG: {(s <= 0).sum()} Werte <= 0")

    ret = s.pct_change().dropna()
    jumps = ret[ret.abs() > 0.15]
    jumps = jumps.reindex(jumps.abs().sort_values(ascending=False).index)
    print(f"    Tagesbewegungen > 15 %: {len(jumps)}  "
          "(Krisentage oder Kontraktwechsel, später prüfen)")
    for d, r in jumps.head(8).items():
        print(f"      {d:%d.%m.%Y}: {r:+.1%}")


# ---------------------------------------------------------------------------
# Grafik
# ---------------------------------------------------------------------------

def plot(storage, weather, ttf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start = pd.Timestamp(PLOT_START)
    fig, (ax1, ax3) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    lines = []
    if storage is not None and "full" in storage:
        st = storage.loc[start:, "full"].dropna()
        lines += ax1.plot(st.index, st, color="#2b6cb0", lw=1.4,
                          label="EU-Gasspeicher (% voll)")
        ax1.set_ylabel("Speicherstand (%)")
        ax1.set_ylim(0, 105)

    if ttf is not None:
        ax2 = ax1.twinx()
        px = ttf.loc[start:, "Close"].dropna()
        lines += ax2.plot(px.index, px, color="#c53030", lw=1.1,
                          label="TTF Front-Month (EUR/MWh, log)")
        ax2.set_yscale("log")
        ax2.set_ylabel("TTF (EUR/MWh, log-Skala)")

    if lines:
        ax1.legend(lines, [l.get_label() for l in lines], loc="upper left")
    ax1.set_title("Gasspeicher vs. TTF-Preis")
    ax1.grid(alpha=0.3)

    if weather is not None:
        hdd = weather.loc[start:, "hdd_mean"].rolling(30, min_periods=20).mean()
        ax3.fill_between(hdd.index, hdd, color="#805ad5", alpha=0.35)
        ax3.plot(hdd.index, hdd, color="#805ad5", lw=1)
        ax3.set_ylabel("Heizgradtage\n(30-Tage-Schnitt)")
        ax3.set_title("Heizbedarf DE / NL / FR / IT", fontsize=10)
    ax3.grid(alpha=0.3)

    fig.text(0.01, 0.005, SOURCE_NOTE, fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.02, 1, 1))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "datencheck.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\n  Grafik gespeichert -> {path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Hauptprogramm
# ---------------------------------------------------------------------------

def main():
    load_dotenv(ROOT / ".env")
    refresh = "--neu" in sys.argv
    api_key = os.getenv("AGSI_API_KEY", "").strip()

    results = {}

    print("\n=== 1/3 Gasspeicher (AGSI+) ===")
    if not api_key:
        print("  Übersprungen: AGSI_API_KEY fehlt in .env")
        results["storage"] = None
    else:
        try:
            results["storage"] = load("storage_eu", lambda: fetch_agsi(api_key, "eu"), refresh)
        except Exception as e:
            print(f"  FEHLER: {e}")
            results["storage"] = None

    print("\n=== 2/3 Wetter (Open-Meteo) ===")
    try:
        results["weather"] = load("weather", fetch_weather, refresh)
    except Exception as e:
        print(f"  FEHLER: {e}")
        results["weather"] = None

    print("\n=== 3/3 TTF-Preis (Yahoo Finance) ===")
    try:
        results["ttf"] = load("ttf", fetch_ttf, refresh)
    except Exception as e:
        print(f"  FEHLER: {e}")
        results["ttf"] = None

    print("\n=== Prüfung ===")
    if results["storage"] is not None:
        check_daily(results["storage"], "EU-Gasspeicher", "full")
    if results["weather"] is not None:
        check_daily(results["weather"], "Wetter", "t_mean")
    if results["ttf"] is not None:
        check_prices(results["ttf"])

    ok = [k for k, v in results.items() if v is not None]
    if ok:
        plot(results["storage"], results["weather"], results["ttf"])

    print(f"\n=== Fertig: {len(ok)}/3 Quellen geladen ===\n")
    return 0 if len(ok) == 3 else 1


if __name__ == "__main__":
    sys.exit(main())
