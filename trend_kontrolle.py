"""
Trendkontrolle für das Speicher-Signal
======================================

Frage:
    Sagt die Speicher-Abweichung die TTF-Rendite noch voraus, wenn man den
    bisherigen Preistrend herausrechnet? Oder ist der Speicher nur ein
    Umweg, um "der Preis steigt schon seit Wochen" zu messen?

Warum das wichtig ist:
    Knappe Speicher und steigende Preise treten oft gleichzeitig auf. Wenn der
    Speicher nur den Trend abbildet, braucht man keine Speicherdaten, dann
    reicht der Preis allein.

Drei Tests:
    1. Partielle Korrelation: Zusammenhang Speicher -> künftige Rendite,
       nachdem der Trend der letzten 20 und 60 Tage aus beiden herausgerechnet ist.
    2. Doppelsortierung: Nur Tage mit ähnlichem Trend vergleichen und schauen,
       ob der Speicher innerhalb dieser Gruppen noch einen Unterschied macht.
    3. Zufallstest: Ist der verbleibende Zusammenhang stärker als bei einem
       zeitlich verschobenen Signal?

Voraussetzung: python signal_analyse.py wurde ausgeführt
               (liest output/signal_daten.csv).

Aufruf:
    python trend_kontrolle.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output"
DATA = OUT_DIR / "signal_daten.csv"

TREND_WINDOWS = (20, 60)   # Trend = Summe der Log-Renditen der letzten 20 / 60 Handelstage
HORIZONS = (5, 20)
TRADING_DAYS = 252
PERIODS = {
    "2018-20 normal": ("2018-01-01", "2020-12-31"),
    "2021-22 Krise": ("2021-01-01", "2022-12-31"),
    "2023-heute": ("2023-01-01", None),
    "Gesamt": ("2018-01-01", None),
}

C_SURFACE = "#fcfcfb"
C_TEXT = "#0b0b0b"
C_TEXT_2 = "#52514e"
C_GRID = "#e4e3df"
C_CAT = ["#2a78d6", "#eb6834"]                       # blau, orange
C_SEQ = {"knapp": "#184f95", "mittel": "#3987e5", "voll": "#9ec5f4"}  # dunkel = knapp
SOURCE_NOTE = "Quellen: GIE AGSI+, Open-Meteo.com (CC BY 4.0), Yahoo Finance"


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

def load():
    if not DATA.exists():
        sys.exit("output/signal_daten.csv fehlt. Zuerst 'python signal_analyse.py' ausführen.")
    df = pd.read_csv(DATA, index_col="date", parse_dates=["date"])
    for w in TREND_WINDOWS:
        # Trend bis einschliesslich Schlusskurs t: am Tag t vollständig bekannt
        df[f"trend{w}"] = df["r_adj"].rolling(w).sum()
    return df


def subset(df, start, end):
    m = df.index >= pd.Timestamp(start)
    if end:
        m &= df.index <= pd.Timestamp(end)
    return df[m]


def rank_corr(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    return d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank())


def partial_rank_corr(d, y, x, controls):
    """Rangkorrelation von x und y, nachdem die Kontrollvariablen
    (linear, auf Rängen) aus beiden herausgerechnet wurden."""
    d = d[[y, x] + controls].dropna().rank()
    C = np.column_stack([np.ones(len(d))] + [d[c].values for c in controls])

    def resid(v):
        return v - C @ np.linalg.lstsq(C, v, rcond=None)[0]

    return np.corrcoef(resid(d[y].values), resid(d[x].values))[0, 1]


def controls():
    return [f"trend{w}" for w in TREND_WINDOWS]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def report_overlap(df):
    print("\n=== 0. Wie eng hängen Speicher und Trend zusammen? ===")
    for w in TREND_WINDOWS:
        rho = rank_corr(df["storage_dev"], df[f"trend{w}"])
        print(f"  Speicher-Abweichung vs. Trend {w} Tage: {rho:+.2f}")
    print("  -> Negativ heisst: knappe Speicher fallen oft mit steigenden Preisen zusammen.")


def report_partial(df):
    print("\n=== 1. Speicher -> künftige Rendite, mit und ohne Trendkontrolle ===")
    print("  Erwartung: negativ. Bleibt der Wert mit Kontrolle deutlich negativ,")
    print("  enthält der Speicher Information, die nicht schon im Trend steckt.\n")
    names = list(PERIODS)
    print(f"  {'':<26}" + "".join(f"{n:>16}" for n in names))
    results = {}
    for h in HORIZONS:
        y = f"fwd_{h}"
        raw = [rank_corr(subset(df, *PERIODS[n])["storage_dev"], subset(df, *PERIODS[n])[y])
               for n in names]
        part = [partial_rank_corr(subset(df, *PERIODS[n]), y, "storage_dev", controls())
                for n in names]
        trend = [rank_corr(subset(df, *PERIODS[n])["trend60"], subset(df, *PERIODS[n])[y])
                 for n in names]
        results[h] = dict(raw=raw, part=part)
        print(f"  {f'{h} Tage: ohne Kontrolle':<26}" + "".join(f"{v:>+16.2f}" for v in raw))
        print(f"  {f'{h} Tage: mit Trendkontrolle':<26}" + "".join(f"{v:>+16.2f}" for v in part))
        print(f"  {f'{h} Tage: nur Trend 60':<26}" + "".join(f"{v:>+16.2f}" for v in trend))
        print()
    return results


def report_double_sort(df, h=20):
    print(f"=== 2. Doppelsortierung: Ø Rendite über {h} Tage (%) ===")
    print("  Zeilen: Tage nach Trend der letzten 60 Tage in drei Gruppen.")
    print("  Spalten: innerhalb jeder Trendgruppe nach Speicher in drei Gruppen.")
    print("  Ist 'knapp' in jeder Zeile höher als 'voll', wirkt der Speicher unabhängig vom Trend.\n")
    d = df[["storage_dev", "trend60", f"fwd_{h}"]].dropna().copy()
    d["Trend"] = pd.qcut(d["trend60"], 3, labels=["Trend runter", "Trend seitwärts", "Trend rauf"])
    d["Speicher"] = d.groupby("Trend", observed=True)["storage_dev"].transform(
        lambda s: pd.qcut(s, 3, labels=False))
    tab = d.groupby(["Trend", "Speicher"], observed=True)[f"fwd_{h}"].mean().unstack()
    tab = np.expm1(tab) * 100
    tab.columns = ["knapp", "mittel", "voll"]
    tab["knapp - voll"] = tab["knapp"] - tab["voll"]
    tab.index.name = None
    txt = tab.apply(lambda c: c.map(lambda v: f"{v:+.1f} %")).to_string()
    print("  " + txt.replace("\n", "\n  "))
    return tab


def report_shift_test(df, n_shifts=1000, seed=0):
    print("\n=== 3. Zufallstest für den Speicher MIT Trendkontrolle (Gesamtzeitraum) ===")
    print("  Speicher-Signal zeitlich verschoben, Trendkontrolle bleibt gleich.")
    print("  p < 0.05 = verbleibender Zusammenhang kaum durch Zufall erklärbar.\n")
    rng = np.random.default_rng(seed)
    for h in HORIZONS:
        y = f"fwd_{h}"
        d = df[["storage_dev", y] + controls()].dropna().copy()
        actual = partial_rank_corr(d, y, "storage_dev", controls())
        vals = d["storage_dev"].values
        null = np.empty(n_shifts)
        for i in range(n_shifts):
            d["storage_dev"] = np.roll(vals, rng.integers(250, len(vals) - 250))
            null[i] = partial_rank_corr(d, y, "storage_dev", controls())
        p = (np.abs(null) >= abs(actual)).mean()
        lo, hi = np.percentile(null, [5, 95])
        print(f"  {h:>2} Tage: rho {actual:+.2f}   Zufallsbereich [{lo:+.2f}, {hi:+.2f}]   p = {p:.2f}")


def report_strategies(df):
    print("\n=== 4. Vergleich einfacher Regeln (explorativ, ohne Kosten) ===")
    print("  Täglich neu entschieden. Wichtig: Diese Regeln wurden NACH Ansicht der")
    print("  Daten gebildet und sind deshalb Hypothesen, keine Belege.\n")
    d = df.loc["2018":]
    nxt = d["r_adj"].shift(-1)
    pos_s = -np.sign(d["storage_dev"])            # long wenn knapp, short wenn voll
    pos_t = np.sign(d["trend60"])                 # long wenn Trend rauf, short wenn runter
    rules = {
        "Nur Speicher": pos_s,
        "Nur Trend 60": pos_t,
        "Speicher, wenn Trend widerspricht": pos_s.where(pos_s != pos_t, 0),
    }
    print(f"  {'':<36}{'im Markt':>10}{'Sharpe':>9}")
    valid = d["storage_dev"].notna() & d["trend60"].notna()
    for name, pos in rules.items():
        pos = pos[valid]
        x = (pos * nxt[valid]).dropna()
        sharpe = x.mean() / x.std() * np.sqrt(TRADING_DAYS)
        print(f"  {name:<36}{(pos != 0).mean():>10.0%}{sharpe:>+9.2f}")
    agree = (pos_s[valid] == pos_t[valid]).mean()
    print(f"\n  Speicher- und Trendregel zeigen an {agree:.0%} der Tage in dieselbe Richtung.")
    print("  Die dritte Zeile ist der härteste Test: Sie handelt nur an Tagen, an denen")
    print("  Speicher und Trend uneinig sind.")


# ---------------------------------------------------------------------------
# Grafik
# ---------------------------------------------------------------------------

def _style(ax):
    ax.set_facecolor(C_SURFACE)
    ax.grid(axis="y", color=C_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_GRID)
    ax.tick_params(colors=C_TEXT_2, labelsize=9)
    ax.title.set_color(C_TEXT)


def plot(partial_results, double_sort):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), facecolor=C_SURFACE,
                                   gridspec_kw={"width_ratios": [1.1, 1]})

    # Links: Doppelsortierung
    x = np.arange(3)
    w = 0.26
    for i, grp in enumerate(["knapp", "mittel", "voll"]):
        vals = double_sort[grp].values
        ax1.bar(x + (i - 1) * w, vals, width=w, color=C_SEQ[grp], label=f"Speicher {grp}",
                edgecolor=C_SURFACE, linewidth=1.5)
    ax1.axhline(0, color=C_TEXT_2, lw=0.8)
    ax1.set_xticks(x, list(double_sort.index))
    ax1.set_ylabel("Ø Rendite nächste 20 Tage (%)", color=C_TEXT_2, fontsize=9)
    ax1.set_title("Gleicher Trend, unterschiedlicher Speicher", loc="left", fontsize=11)
    ax1.legend(frameon=False, fontsize=9, labelcolor=C_TEXT_2)
    _style(ax1)

    # Rechts: Korrelation ohne / mit Trendkontrolle (20 Tage)
    names = list(PERIODS)
    res = partial_results[20]
    x = np.arange(len(names))
    w = 0.36
    ax2.bar(x - w / 2, res["raw"], width=w, color=C_CAT[0], label="ohne Trendkontrolle",
            edgecolor=C_SURFACE, linewidth=1.5)
    ax2.bar(x + w / 2, res["part"], width=w, color=C_CAT[1], label="mit Trendkontrolle",
            edgecolor=C_SURFACE, linewidth=1.5)
    for xi, v in zip(x + w / 2, res["part"]):
        ax2.annotate(f"{v:+.2f}", (xi, v), xytext=(0, -12), textcoords="offset points",
                     ha="center", fontsize=8, color=C_TEXT_2)
    ax2.axhline(0, color=C_TEXT_2, lw=0.8)
    ax2.set_xticks(x, [n.replace(" ", "\n", 1) for n in names])
    ax2.set_ylabel("Rangkorrelation mit Rendite 20 Tage", color=C_TEXT_2, fontsize=9)
    ax2.set_title("Speicher-Signal vor und nach Herausrechnen des Trends", loc="left", fontsize=11)
    ax2.legend(frameon=False, fontsize=9, labelcolor=C_TEXT_2, loc="lower left")
    lo = min(min(res["raw"]), min(res["part"]))
    ax2.set_ylim(min(lo * 1.25, -0.1), 0.1)
    _style(ax2)

    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=8, color=C_TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = OUT_DIR / "trendkontrolle.png"
    fig.savefig(path, dpi=150, facecolor=C_SURFACE)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------

def main():
    df = load()
    df = df.loc["2018":]
    print(f"\nStichprobe: {df.index.min():%d.%m.%Y} bis {df.index.max():%d.%m.%Y}, "
          f"{len(df)} Handelstage")
    report_overlap(df)
    partial_results = report_partial(df)
    double_sort = report_double_sort(df)
    report_shift_test(df)
    report_strategies(df)
    path = plot(partial_results, double_sort)
    print(f"\n  Grafik gespeichert -> {path.relative_to(ROOT)}\n")


if __name__ == "__main__":
    main()
