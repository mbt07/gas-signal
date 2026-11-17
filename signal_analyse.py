"""
Signal-Analyse für das Gas-Signal-Projekt
=========================================

Forschungsfrage:
    Sagen knappe Gasspeicher und kälteres Wetter als normal die
    TTF-Preisbewegung der nächsten Tage voraus?

Ablauf:
    1. Signale bauen
       - Speicher-Abweichung: EU-Speicherstand minus Durchschnitt der
         letzten 5 Jahre am selben Kalendertag (in Prozentpunkten)
       - Heizbedarf-Anomalie: Heizgradtage der letzten 7 Tage minus
         Normalwert der letzten 5 Jahre
       Beide Signale nutzen nur Daten, die am jeweiligen Handelstag schon
       veröffentlicht waren (siehe Verzögerungen unten).
    2. Preise bereinigen: Rendite am Tag des Kontraktwechsels auf 0 setzen.
    3. Testen: Zusammenhang Signal -> Rendite der nächsten 5 / 20 Handelstage,
       getrennt nach Phasen und Jahreszeit.
    4. Einfache Regel testen: long, wenn Speicher knapp UND kälter als normal.

Voraussetzung: python datencheck.py wurde einmal ausgeführt (CSVs in data/raw/).

Aufruf:
    python signal_analyse.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Annahmen - VOR dem Test festgelegt und bewusst nicht optimiert.
# Wer diese Werte so lange dreht, bis das Ergebnis gut aussieht,
# betreibt Data Mining statt Forschung.
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "output"

STORAGE_LAG_DAYS = 2   # AGSI veröffentlicht den Speicherstand eines Gastags verzögert
WEATHER_LAG_DAYS = 1   # Tagesmitteltemperatur ist erst nach Tagesende bekannt
NORMAL_YEARS = 5       # Normalwert = Schnitt der letzten 5 Jahre
MIN_YEARS = 3          # mindestens so viele Vorjahre für einen Normalwert
HDD_WINDOW = 7         # Heizgradtage: Schnitt der letzten 7 Tage
HORIZONS = (5, 20)     # Prognosehorizonte in Handelstagen
ANALYSIS_START = "2018-01-01"
TRADING_DAYS = 252

PERIODS = {
    "2018-20 normal": ("2018-01-01", "2020-12-31"),
    "2021-22 Krise": ("2021-01-01", "2022-12-31"),
    "2023-heute": ("2023-01-01", None),
}
WINTER_MONTHS = (10, 11, 12, 1, 2, 3)

SIGNALS = {
    "storage_dev": "Speicher-Abweichung",
    "hdd_anom": "Heizbedarf-Anomalie",
}
# Erwartete Richtung laut Hypothese: knapper Speicher (negativ) -> Preis steigt,
# mehr Heizbedarf als normal (positiv) -> Preis steigt.
EXPECTED_SIGN = {"storage_dev": -1, "hdd_anom": +1}

# Farben (validierte Referenzpalette, helles Theme)
C_SURFACE = "#fcfcfb"
C_TEXT = "#0b0b0b"
C_TEXT_2 = "#52514e"
C_GRID = "#e4e3df"
C_BAND = "#f0efec"
C_SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # blau, orange, aqua
SOURCE_NOTE = "Quellen: GIE AGSI+, Open-Meteo.com (CC BY 4.0), Yahoo Finance"


# ---------------------------------------------------------------------------
# Daten laden
# ---------------------------------------------------------------------------

def load_csv(name):
    path = RAW_DIR / f"{name}.csv"
    if not path.exists():
        sys.exit(f"Datei fehlt: {path.relative_to(ROOT)}. Zuerst 'python datencheck.py' ausführen.")
    return pd.read_csv(path, index_col="date", parse_dates=["date"]).sort_index()


# ---------------------------------------------------------------------------
# 1. Signale
# ---------------------------------------------------------------------------

def seasonal_normal(series, years=NORMAL_YEARS, min_years=MIN_YEARS):
    """Durchschnitt derselben Kalendertage in den Vorjahren (nur Vergangenheit)."""
    s = series.asfreq("D")
    past = pd.concat([s.shift(365 * k) for k in range(1, years + 1)], axis=1)
    normal = past.mean(axis=1)
    normal[past.notna().sum(axis=1) < min_years] = np.nan
    return normal


def available_on(series, trade_dates, lag_days):
    """Letzter Wert, der am jeweiligen Handelstag schon bekannt war."""
    s = series.dropna().copy()
    s.index = s.index + pd.Timedelta(days=lag_days)
    return s.reindex(trade_dates, method="ffill", tolerance=pd.Timedelta(days=10))


def build_signals(storage, weather):
    full = storage["full"].asfreq("D")
    storage_normal = seasonal_normal(full)
    storage_dev = full - storage_normal

    hdd7 = weather["hdd_mean"].asfreq("D").rolling(HDD_WINDOW, min_periods=5).mean()
    # Normalwert zusätzlich über +/- 7 Tage glätten. Das bleibt ohne Blick in die
    # Zukunft, weil alle Werte aus Vorjahren stammen.
    hdd_normal = seasonal_normal(hdd7).rolling(15, center=True, min_periods=8).mean()
    hdd_anom = hdd7 - hdd_normal

    return pd.DataFrame({
        "storage_full": full,
        "storage_normal": storage_normal,
        "storage_dev": storage_dev,
        "hdd7": hdd7,
        "hdd_normal": hdd_normal,
        "hdd_anom": hdd_anom,
    })


# ---------------------------------------------------------------------------
# 2. Preise und Kontraktwechsel
# ---------------------------------------------------------------------------

def prepare_prices(ttf):
    """
    Log-Renditen des TTF Front-Month mit Bereinigung der Kontraktwechsel.

    TTF-Monatskontrakte laufen zwei Geschäftstage vor Beginn des Liefermonats aus.
    Am folgenden Handelstag, praktisch dem letzten Handelstag des Monats,
    springt TTF=F auf den nächsten Kontrakt. Die Rendite an diesem Tag ist
    ein Datensprung und keine echte Preisbewegung. Wir setzen sie auf 0.
    """
    px = ttf["Close"].dropna()
    px = px[px > 0]
    r = np.log(px).diff().dropna()

    month = r.index.to_period("M")
    is_last_of_month = pd.Series(month, index=r.index) != pd.Series(month, index=r.index).shift(-1)
    is_last_of_month.iloc[-1] = False          # laufender Monat ist noch nicht vorbei
    roll = is_last_of_month.astype(bool)

    r_adj = r.where(~roll, 0.0)
    return pd.DataFrame({
        "close": px.reindex(r.index),
        "r": r,
        "r_adj": r_adj,
        "roll_day": roll,
        "price_adj": np.exp(r_adj.cumsum()) * px.iloc[0],
    })


def forward_return(r_adj, h):
    """Summe der Log-Renditen von t+1 bis t+h (Signal bei Schlusskurs t bekannt)."""
    return r_adj[::-1].rolling(h).sum()[::-1].shift(-1)


# ---------------------------------------------------------------------------
# Statistik-Helfer
# ---------------------------------------------------------------------------

def period_mask(index, start, end):
    m = index >= pd.Timestamp(start)
    if end:
        m &= index <= pd.Timestamp(end)
    return m


def subsets(df):
    """Alle Teilstichproben: Phasen, Gesamt, Winter, Sommer."""
    out = {name: df[period_mask(df.index, a, b)] for name, (a, b) in PERIODS.items()}
    out["Gesamt"] = df
    winter = df.index.month.isin(WINTER_MONTHS)
    out["Winter"] = df[winter]
    out["Sommer"] = df[~winter]
    return out


def rank_corr(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    if len(d) < 30:
        return np.nan, len(d)
    return d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank()), len(d)


def fmt_corr(rho, n, h):
    """Rangkorrelation mit grobem Signifikanz-Stern.

    Überlappende Renditen (z. B. 20-Tage-Fenster, täglich neu) sind stark
    voneinander abhängig. Wir rechnen deshalb mit n/h effektiven Beobachtungen.
    """
    if np.isnan(rho):
        return "    -  "
    n_eff = max(n / h, 3)
    t = rho * np.sqrt(n_eff - 2) / np.sqrt(max(1 - rho ** 2, 1e-9))
    star = "*" if abs(t) > 2 else " "
    return f"{rho:+.2f}{star} "


def strategy_stats(r):
    r = r.dropna()
    if len(r) < 20:
        return dict(ret=np.nan, vol=np.nan, sharpe=np.nan, mdd=np.nan)
    ann_ret = np.exp(r.mean() * TRADING_DAYS) - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    sharpe = (r.mean() * TRADING_DAYS) / vol if vol > 0 else np.nan
    eq = np.exp(r.cumsum())
    mdd = (eq / eq.cummax() - 1).min()
    return dict(ret=ann_ret, vol=vol, sharpe=sharpe, mdd=mdd)


# ---------------------------------------------------------------------------
# 3. Auswertung
# ---------------------------------------------------------------------------

def report_rolls(prices):
    absr = prices["r"].abs()
    roll = prices["roll_day"]
    print("\n=== Kontraktwechsel ===")
    print(f"  Als Wechseltag markiert: {roll.sum()} Tage (letzter Handelstag jedes Monats)")
    print(f"  Median |Rendite| an Wechseltagen:  {absr[roll].median():.2%}")
    print(f"  Median |Rendite| an anderen Tagen: {absr[~roll].median():.2%}")
    print("  -> Ist der erste Wert deutlich grösser, bestätigt das die Bereinigung.")
    big = prices.loc[~roll & (absr > 0.15), "r"]
    print(f"  Verbleibende Tagesbewegungen > 15 % (echte Ereignisse?): {len(big)}")
    for d, v in big.reindex(big.abs().sort_values(ascending=False).index).head(6).items():
        print(f"    {d:%d.%m.%Y}: {np.expm1(v):+.1%}")


def report_correlations(df):
    print("\n=== 1. Rangkorrelation Signal -> zukünftige Rendite ===")
    print("  Erwartung: Speicher negativ (knapp -> Preis steigt), Heizbedarf positiv.")
    print("  * = grob signifikant (|t| > 2, mit Korrektur für überlappende Renditen)\n")
    subs = subsets(df)
    names = list(subs)
    header = "  " + " " * 28 + "".join(f"{n[:14]:>15}" for n in names)
    print(header)
    for sig, label in SIGNALS.items():
        for h in HORIZONS:
            cells = []
            for n in names:
                rho, cnt = rank_corr(subs[n][sig], subs[n][f"fwd_{h}"])
                cells.append(f"{fmt_corr(rho, cnt, h):>15}")
            print(f"  {label + f' ({h} Tage)':<28}" + "".join(cells))


def quintile_table(df, sig, h):
    d = df[[sig, f"fwd_{h}"]].dropna().copy()
    d["q"] = pd.qcut(d[sig], 5, labels=[f"Q{i}" for i in range(1, 6)])
    rows = {}
    for name, sub in subsets(d).items():
        if name in ("Winter", "Sommer"):
            continue
        rows[name] = sub.groupby("q", observed=False)[f"fwd_{h}"].mean().apply(np.expm1)
    table = pd.DataFrame(rows)
    table.index = table.index.astype(str)
    table.index.name = None
    table.loc["Q5-Q1"] = table.loc["Q5"] - table.loc["Q1"]
    return table


def report_quintiles(df):
    print("\n=== 2. Durchschnittliche Rendite nach Signal-Fünftel ===")
    print("  Q1 = niedrigste Signalwerte, Q5 = höchste (Grenzen über die ganze Stichprobe).")
    tables = {}
    for sig, label in SIGNALS.items():
        for h in HORIZONS:
            t = quintile_table(df, sig, h)
            tables[(sig, h)] = t
            print(f"\n  {label}, Rendite über {h} Handelstage")
            txt = (t * 100).apply(lambda col: col.map(lambda v: f"{v:+.1f} %")).to_string()
            print("  " + txt.replace("\n", "\n  "))
    return tables


def apply_rules(df):
    long_ = (df["storage_dev"] < 0) & (df["hdd_anom"] > 0)
    short = (df["storage_dev"] > 0) & (df["hdd_anom"] < 0)
    valid = df["storage_dev"].notna() & df["hdd_anom"].notna()
    df["pos_long_flat"] = np.where(valid, long_.astype(float), np.nan)
    df["pos_long_short"] = np.where(valid, long_.astype(float) - short.astype(float), np.nan)
    # Position am Schluss von t verdient die Rendite von t+1
    nxt = df["r_adj"].shift(-1)
    df["ret_long_flat"] = df["pos_long_flat"] * nxt
    df["ret_long_short"] = df["pos_long_short"] * nxt
    df["ret_buy_hold"] = nxt.where(valid)
    return df


def report_rules(df):
    print("\n=== 3. Regel: long, wenn Speicher knapp UND kälter als normal ===")
    print("  Täglich neu entschieden, ohne Handelskosten, Wechseltage bereinigt.\n")
    print(f"  {'':<16}{'Tage im Markt':>14}{'Rendite p.a.':>14}{'Volatilität':>13}"
          f"{'Sharpe':>9}{'Max. Verlust':>14}")
    for name, sub in subsets(df).items():
        if name in ("Winter", "Sommer"):
            continue
        print(f"  {name}")
        for col, label in [("ret_long_flat", "Long/Flat"),
                           ("ret_long_short", "Long/Short"),
                           ("ret_buy_hold", "Immer long")]:
            s = strategy_stats(sub[col])
            if col == "ret_long_flat":
                in_mkt = (sub["pos_long_flat"] == 1).mean()
            elif col == "ret_long_short":
                in_mkt = (sub["pos_long_short"] != 0).mean()
            else:
                in_mkt = 1.0
            print(f"    {label:<14}{in_mkt:>13.0%}{s['ret']:>14.1%}{s['vol']:>13.1%}"
                  f"{s['sharpe']:>9.2f}{s['mdd']:>14.1%}")


# ---------------------------------------------------------------------------
# 4. Grafiken
# ---------------------------------------------------------------------------

def _style(ax):
    ax.set_facecolor(C_SURFACE)
    ax.grid(axis="y", color=C_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_GRID)
    ax.tick_params(colors=C_TEXT_2, labelsize=9)
    ax.title.set_color(C_TEXT)


def _crisis_band(ax):
    a, b = PERIODS["2021-22 Krise"]
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=C_BAND, zorder=0, lw=0)


def plot_signals(df):
    import matplotlib.pyplot as plt

    d = df.loc[ANALYSIS_START:]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, facecolor=C_SURFACE,
                             gridspec_kw={"height_ratios": [1.3, 1, 1]})

    ax = axes[0]
    ax.plot(d.index, d["price_adj"], color=C_SERIES[0], lw=1.6)
    ax.set_yscale("log")
    ax.set_title("TTF Front-Month, Kontraktwechsel bereinigt (EUR/MWh, log-Skala)",
                 loc="left", fontsize=11)

    ax = axes[1]
    ax.plot(d.index, d["storage_dev"], color=C_SERIES[0], lw=1.6)
    ax.axhline(0, color=C_TEXT_2, lw=0.8)
    ax.set_title("Speicher-Abweichung vom 5-Jahres-Normalwert (Prozentpunkte)  "
                 "unter 0 = knapper als üblich", loc="left", fontsize=11)

    ax = axes[2]
    ax.plot(d.index, d["hdd_anom"], color=C_SERIES[0], lw=1.2)
    ax.axhline(0, color=C_TEXT_2, lw=0.8)
    ax.set_title("Heizbedarf-Anomalie (Heizgradtage, 7-Tage-Schnitt)  "
                 "über 0 = kälter als üblich", loc="left", fontsize=11)

    for ax in axes:
        _style(ax)
        _crisis_band(ax)
    axes[0].text(pd.Timestamp("2021-01-15"), 0.97, "Krise 2021-22",
                 transform=axes[0].get_xaxis_transform(), va="top",
                 color=C_TEXT_2, fontsize=9)
    fig.text(0.01, 0.005, SOURCE_NOTE, fontsize=8, color=C_TEXT_2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path = OUT_DIR / "signale.png"
    fig.savefig(path, dpi=150, facecolor=C_SURFACE)
    plt.close(fig)
    return path


def _quintile_bars(ax, table, title):
    periods = list(PERIODS)
    t = table.loc[[f"Q{i}" for i in range(1, 6)], periods] * 100
    x = np.arange(5)
    w = 0.26
    for i, p in enumerate(periods):
        ax.bar(x + (i - 1) * w, t[p], width=w, color=C_SERIES[i], label=p,
               edgecolor=C_SURFACE, linewidth=1.5)
    ax.axhline(0, color=C_TEXT_2, lw=0.8)
    ax.set_xticks(x, ["Q1\nniedrig", "Q2", "Q3", "Q4", "Q5\nhoch"])
    ax.set_ylabel("Ø Rendite (%)", color=C_TEXT_2, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11)
    _style(ax)


def plot_results(df, tables):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 10), facecolor=C_SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    _quintile_bars(ax1, tables[("storage_dev", 20)],
                   "Speicher-Abweichung -> Rendite 20 Tage")
    _quintile_bars(ax2, tables[("hdd_anom", 5)],
                   "Heizbedarf-Anomalie -> Rendite 5 Tage")
    ax1.legend(frameon=False, fontsize=9, labelcolor=C_TEXT_2, loc="best")

    d = df.loc[ANALYSIS_START:]
    curves = [("ret_long_flat", "Regel Long/Flat"),
              ("ret_long_short", "Regel Long/Short"),
              ("ret_buy_hold", "Immer long")]
    for i, (col, label) in enumerate(curves):
        eq = np.exp(d[col].fillna(0).cumsum())
        ax3.plot(eq.index, eq, color=C_SERIES[i], lw=1.8, label=label)
        ax3.annotate(f"{label}  {eq.iloc[-1]:.2f}x", xy=(eq.index[-1], eq.iloc[-1]),
                     xytext=(6, 0), textcoords="offset points", va="center",
                     fontsize=9, color=C_TEXT_2)
    ax3.axhline(1, color=C_TEXT_2, lw=0.8)
    ax3.set_yscale("log")
    ax3.set_title("Wert von 1 EUR, täglich neu entschieden (ohne Kosten, log-Skala)",
                  loc="left", fontsize=11)
    ax3.legend(frameon=False, fontsize=9, labelcolor=C_TEXT_2, loc="upper left")
    _style(ax3)
    _crisis_band(ax3)
    ax3.set_xlim(right=d.index[-1] + pd.Timedelta(days=500))

    fig.text(0.01, 0.005, SOURCE_NOTE, fontsize=8, color=C_TEXT_2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path = OUT_DIR / "ergebnisse.png"
    fig.savefig(path, dpi=150, facecolor=C_SURFACE)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Hauptprogramm
# ---------------------------------------------------------------------------

def main():
    import matplotlib
    matplotlib.use("Agg")

    storage = load_csv("storage_eu")
    weather = load_csv("weather")
    ttf = load_csv("ttf")

    signals = build_signals(storage, weather)
    prices = prepare_prices(ttf)

    df = prices.copy()
    for col in ("storage_full", "storage_normal", "storage_dev"):
        df[col] = available_on(signals[col], df.index, STORAGE_LAG_DAYS)
    for col in ("hdd7", "hdd_normal", "hdd_anom"):
        df[col] = available_on(signals[col], df.index, WEATHER_LAG_DAYS)
    for h in HORIZONS:
        df[f"fwd_{h}"] = forward_return(df["r_adj"], h)
    df = apply_rules(df)

    report_rolls(prices)

    df = df.loc[ANALYSIS_START:]
    print(f"\n=== Stichprobe ===\n  {df.index.min():%d.%m.%Y} bis {df.index.max():%d.%m.%Y}, "
          f"{len(df)} Handelstage")
    print("  Annahmen: Speicher mit 2 Tagen, Wetter mit 1 Tag Verzögerung; Normalwert = "
          "Schnitt der letzten 5 Jahre")

    report_correlations(df)
    tables = report_quintiles(df)
    report_rules(df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "signal_daten.csv")
    p1 = plot_signals(df)
    p2 = plot_results(df, tables)
    print(f"\n  Gespeichert: {p1.relative_to(ROOT)}, {p2.relative_to(ROOT)}, "
          f"output/signal_daten.csv")
    print("\n  Hinweis: Das ist ein erster Test, kein Beweis. Ein Ergebnis zählt erst,")
    print("  wenn es in mehreren Phasen in die erwartete Richtung zeigt.\n")


if __name__ == "__main__":
    main()
