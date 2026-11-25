"""
Dashboard für das Gas-Signal-Projekt (Seite auf Englisch)
====================================

Erzeugt eine Webseite (docs/index.html), die über GitHub Pages öffentlich
erreichbar ist. Sie zeigt den Live-Stand des Paper Tradings und die
wichtigsten Ergebnisse aus dem Backtest.

Zwei Modi:
    python dashboard.py --backtest
        Einmalig lokal ausführen (nachdem signal_analyse.py gelaufen ist).
        Speichert die Backtest-Ergebnisse als docs/backtest.json.
        Das ist der eingefrorene Forschungsstand, er ändert sich danach nicht mehr.

    python dashboard.py
        Baut die Seite aus backtest.json und paper_trading/journal.csv.
        Läuft jeden Abend automatisch in GitHub Actions nach dem Paper Trading.
"""

import io
import json
import math
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Einstellungen: vor dem Veröffentlichen prüfen und bei Bedarf anpassen
# ---------------------------------------------------------------------------

AUTHOR = "Arim Mbiti"
AFFILIATION = "International Affairs"
REPO_URL = ""   # z. B. "https://github.com/DEINNAME/gas-signal", sobald das Repository öffentlich ist
LIVE_START = "17.11.2026"

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
BACKTEST_JSON = DOCS / "backtest.json"
JOURNAL = ROOT / "paper_trading" / "journal.csv"
SIGNAL_DATA = ROOT / "output" / "signal_daten.csv"
TZ = ZoneInfo("Europe/Zurich")


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

def clean(x):
    """Zahlen JSON-tauglich machen (NaN -> None, numpy -> float)."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(float(x)) else round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


def pct(v, dec=1, signed=True):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    s = f"{v * 100:+.{dec}f}" if signed else f"{v * 100:.{dec}f}"
    return s.replace("-", "−") + " %"


def num(v, dec=2, signed=True):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    s = f"{v:+.{dec}f}" if signed else f"{v:.{dec}f}"
    return s.replace("-", "−")


def dmy(s):
    return pd.Timestamp(s).strftime("%d.%m.%Y") if s and not pd.isna(s) else "–"


# ---------------------------------------------------------------------------
# Modus 1: Backtest-Ergebnisse exportieren
# ---------------------------------------------------------------------------

def shift_test(d, y, x, controls=None, n=1000, seed=0):
    """Zufallstest: Signal zeitlich verschieben, wie oft ist es zufällig so stark?"""
    import trend_kontrolle as tk

    d = d[[x, y] + (controls or [])].dropna().copy()

    def stat(frame):
        if controls:
            return tk.partial_rank_corr(frame, y, x, controls)
        return tk.rank_corr(frame[x], frame[y])

    actual = stat(d)
    rng = np.random.default_rng(seed)
    vals = d[x].values
    null = np.empty(n)
    for i in range(n):
        d[x] = np.roll(vals, rng.integers(250, len(vals) - 250))
        null[i] = stat(d)
    return actual, float((np.abs(null) >= abs(actual)).mean())


def export_backtest():
    import signal_analyse as sa
    import trend_kontrolle as tk

    if not SIGNAL_DATA.exists():
        sys.exit("output/signal_daten.csv fehlt. Zuerst 'python signal_analyse.py' ausführen.")
    df = pd.read_csv(SIGNAL_DATA, index_col="date", parse_dates=["date"])
    for w in tk.TREND_WINDOWS:
        df[f"trend{w}"] = df["r_adj"].rolling(w).sum()
    df = df.loc["2018":]
    periods = list(tk.PERIODS)
    print("Berechne Backtest-Ergebnisse ...")

    # Zeitreihen (wöchentlich, damit die Seite schnell lädt)
    wk = df[["price_adj", "close", "storage_dev", "hdd_anom"]].resample("W-FRI").last()
    wk = wk.dropna(subset=["price_adj"])
    series = {"dates": [d.strftime("%Y-%m-%d") for d in wk.index]}
    for c in wk.columns:
        series[c] = wk[c].tolist()

    # Korrelationen pro Phase
    corr = {}
    for sig in ("storage_dev", "hdd_anom"):
        corr[sig] = {}
        for h in (5, 20):
            corr[sig][str(h)] = [
                tk.rank_corr(tk.subset(df, *tk.PERIODS[p])[sig], tk.subset(df, *tk.PERIODS[p])[f"fwd_{h}"])
                for p in periods]

    # Fünftel (Speicher, 20 Tage)
    q = sa.quintile_table(df, "storage_dev", 20)
    quint = {"rows": list(q.index), "cols": list(q.columns),
             "values": [[q.loc[r, c] for c in q.columns] for r in q.index]}

    # Trendkontrolle
    with redirect_stdout(io.StringIO()):
        partial = tk.report_partial(df)
        ds = tk.report_double_sort(df)
    double_sort = {"rows": list(ds.index), "cols": list(ds.columns),
                   "values": [[ds.loc[r, c] / 100 for c in ds.columns] for r in ds.index]}

    # Zufallstests (Gesamtzeitraum)
    print("Zufallstests (dauert einen Moment) ...")
    ctrl = [f"trend{w}" for w in tk.TREND_WINDOWS]
    tests = {}
    for h in (5, 20):
        rho, p = shift_test(df, f"fwd_{h}", "storage_dev")
        rho_c, p_c = shift_test(df, f"fwd_{h}", "storage_dev", ctrl)
        tests[str(h)] = {"rho": rho, "p": p, "rho_trend": rho_c, "p_trend": p_c}

    # Regeln (explorativ bzw. ursprüngliche Hypothese)
    nxt = df["r_adj"].shift(-1)
    valid = df["storage_dev"].notna() & df["trend60"].notna()

    def sharpe(pos):
        x = (pos[valid] * nxt[valid]).dropna()
        return x.mean() / x.std() * np.sqrt(252)

    rules = {
        "storage_ls_sharpe": sharpe(-np.sign(df["storage_dev"])),
        "trend_ls_sharpe": sharpe(np.sign(df["trend60"])),
        "agree": float((np.sign(-df["storage_dev"][valid]) == np.sign(df["trend60"][valid])).mean()),
        "orig_rule_ann_return": sa.strategy_stats(df["ret_long_flat"])["ret"],
        "orig_rule_ls_mdd": sa.strategy_stats(df["ret_long_short"])["mdd"],
        "buy_hold_total": float(np.expm1(df["r_adj"].sum())),
        "raw_total": float(df["close"].iloc[-1] / df["close"].iloc[0] - 1),
    }

    data = {
        "meta": {"start": df.index.min().strftime("%Y-%m-%d"),
                 "end": df.index.max().strftime("%Y-%m-%d"),
                 "days": int(len(df)),
                 "exported": datetime.now(TZ).strftime("%Y-%m-%d")},
        "periods": periods,
        "series": series,
        "corr": corr,
        "quintiles": quint,
        "partial": {str(h): v for h, v in partial.items()},
        "double_sort": double_sort,
        "overlap_trend60": tk.rank_corr(df["storage_dev"], df["trend60"]),
        "tests": tests,
        "rules": rules,
    }
    BACKTEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    BACKTEST_JSON.write_text(json.dumps(clean(data), ensure_ascii=False), encoding="utf-8")
    print(f"Gespeichert: {BACKTEST_JSON.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Modus 2: Seite bauen
# ---------------------------------------------------------------------------

def live_data():
    if not JOURNAL.exists():
        return None
    j = pd.read_csv(JOURNAL)
    if j.empty:
        return None
    last = j.iloc[-1]
    done = j.dropna(subset=["rendite"]).copy()
    out = {
        "signal_datum": last["signal_datum"], "gastag": last["gastag"],
        "voll": last["speicher_voll"], "normal": last["speicher_normal"],
        "abw": last["speicher_abweichung"],
        "pos_speicher": int(last["pos_speicher"]),
        "pos_trend": None if pd.isna(last["pos_trend"]) else int(last["pos_trend"]),
        "n_signals": int(len(j)), "n_done": int(len(done)),
        "cum": {}, "hit": {}, "equity": None, "rows": [],
    }
    for col, key in [("ergebnis_speicher", "speicher"), ("ergebnis_trend", "trend"),
                     ("rendite", "long")]:
        x = done[col].dropna()
        out["cum"][key] = float(np.expm1(x.sum())) if len(x) else None
        active = x[x != 0]
        out["hit"][key] = float((active > 0).mean()) if len(active) else None
    if len(done) >= 2:
        out["equity"] = {
            "dates": done["ausstieg_datum"].tolist(),
            "speicher": (100 * np.exp(done["ergebnis_speicher"].fillna(0).cumsum())).tolist(),
            "trend": (100 * np.exp(done["ergebnis_trend"].fillna(0).cumsum())).tolist(),
            "long": (100 * np.exp(done["rendite"].fillna(0).cumsum())).tolist(),
        }
    for _, r in j.tail(10).iloc[::-1].iterrows():
        out["rows"].append({
            "datum": r["signal_datum"], "abw": r["speicher_abweichung"],
            "pos_s": int(r["pos_speicher"]),
            "pos_t": None if pd.isna(r["pos_trend"]) else int(r["pos_trend"]),
            "ret": None if pd.isna(r["rendite"]) else float(np.expm1(r["rendite"])),
            "res": None if pd.isna(r["ergebnis_speicher"]) else float(np.expm1(r["ergebnis_speicher"])),
            "roll": r.get("wechseltag") == "ja",
        })
    return out


def pos_label(p):
    return {1: "LONG", -1: "SHORT", 0: "keine"}.get(p, "–")


def render_tiles(live):
    if live is None:
        return ('<div class="tile wide"><div class="tile-label">Live-Test</div>'
                '<div class="tile-value">startet</div>'
                '<div class="tile-sub">Das erste Signal erscheint nach dem nächsten Abendlauf.</div></div>')
    p = live["pos_speicher"]
    cls = "long" if p == 1 else "short" if p == -1 else ""
    tiles = [
        ("Aktuelle Position, Speicher-Regel",
         f'<span class="pos {cls}">{pos_label(p)}</span>',
         f'Signal vom {dmy(live["signal_datum"])}'),
        ("Speicher vs. 5-Jahres-Normalwert",
         f'{num(live["abw"], 1)} Pp.',
         f'{live["voll"]:.1f} % statt {live["normal"]:.1f} % (Gastag {dmy(live["gastag"])})'),
    ]
    if live["n_done"]:
        hit = live["hit"]["speicher"]
        tiles.append(("Live-Ergebnis Speicher-Regel", pct(live["cum"]["speicher"]),
                      f'{live["n_done"]} ausgewertete Tage · Trefferquote '
                      f'{pct(hit, 0, False) if hit is not None else "–"}'))
        tiles.append(("Zum Vergleich: Trend-Regel", pct(live["cum"]["trend"]),
                      f'Immer long: {pct(live["cum"]["long"])}'))
    else:
        tiles.append(("Live-Ergebnis", "folgt",
                      "Ein Signal wird nach Ein- und Ausstieg ausgewertet, meist 3 Handelstage später."))
        n = live["n_signals"]
        tiles.append(("Live-Test seit", LIVE_START, f'{n} Signal{"e" if n != 1 else ""} bisher'))
    return "".join(
        f'<div class="tile"><div class="tile-label">{a}</div>'
        f'<div class="tile-value">{b}</div><div class="tile-sub">{c}</div></div>'
        for a, b, c in tiles)


def render_live_table(live):
    if live is None:
        return ""
    rows = []
    for r in live["rows"]:
        roll = ' <span class="muted" title="Kontraktwechsel, Rendite = 0">(Wechsel)</span>' if r["roll"] else ""
        rows.append(
            f'<tr><td>{dmy(r["datum"])}</td><td class="num">{num(r["abw"], 1)}</td>'
            f'<td>{pos_label(r["pos_s"])}</td><td>{pos_label(r["pos_t"])}</td>'
            f'<td class="num">{pct(r["ret"], 2) if r["ret"] is not None else "offen"}{roll}</td>'
            f'<td class="num">{pct(r["res"], 2) if r["res"] is not None else "offen"}</td></tr>')
    return ('<div class="table-wrap"><table><thead><tr><th>Signal</th><th class="num">Speicher-Abw. (Pp.)</th>'
            '<th>Speicher-Regel</th><th>Trend-Regel</th><th class="num">Gaspreis</th>'
            '<th class="num">Ergebnis Speicher-Regel</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


def render_corr_table(bt):
    periods = bt["periods"]
    raw = bt["partial"]["20"]["raw"]
    part = bt["partial"]["20"]["part"]
    head = "".join(f'<th class="num">{p}</th>' for p in periods)
    return (
        '<div class="table-wrap"><table><thead><tr><th>Speicher → Rendite 20 Tage</th>' + head +
        '</tr></thead><tbody>'
        '<tr><td>ohne Trendkontrolle</td>' + "".join(f'<td class="num">{num(v)}</td>' for v in raw) + '</tr>'
        '<tr><td>mit Trendkontrolle</td>' + "".join(f'<td class="num">{num(v)}</td>' for v in part) + '</tr>'
        '</tbody></table></div>'
        '<p class="note">Rangkorrelation. Negativ heisst: knapper Speicher, danach steigender Preis. '
        '„Mit Trendkontrolle“ = nach Herausrechnen des Preistrends der letzten 20 und 60 Handelstage.</p>')


def render_findings(bt):
    q = bt["quintiles"]
    gi = q["cols"].index("Gesamt")
    q1, q5 = q["values"][0][gi], q["values"][4][gi]
    t5, t20 = bt["tests"]["5"], bt["tests"]["20"]
    hdd = bt["corr"]["hdd_anom"]
    hdd_vals = hdd["5"] + hdd["20"]
    return f"""
<li><strong>Knappe Speicher, steigende Preise.</strong> Im knappsten Fünftel der Tage stieg der
Gaspreis in den folgenden 20 Handelstagen im Schnitt um {pct(q1)}, im vollsten Fünftel
veränderte er sich um {pct(q5)}. Das gilt in allen drei Phasen.</li>
<li><strong>Mehr als nur der Preistrend.</strong> Knappe Speicher fallen oft mit steigenden Preisen
zusammen (Korrelation {num(bt['overlap_trend60'])}). Nach Herausrechnen des Trends bleibt ein eigener
Effekt: auf 5 Tage statistisch gesichert (p = {t5['p_trend']:.2f}), auf 20 Tage nicht
(p = {t20['p_trend']:.2f}). Seit 2021 deutlich, 2018–20 fast nur Trend.</li>
<li><strong>Das Wetter sagt nichts voraus.</strong> Die Abweichung des Heizbedarfs vom Normalwert hängt
in keiner Phase mit dem künftigen Preis zusammen (Korrelationen zwischen {num(min(hdd_vals))} und
{num(max(hdd_vals))}).</li>"""


TEMPLATE = r"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gas-Signal: Sagen Gasspeicher den Gaspreis voraus?</title>
<meta name="description" content="Alternative-Data-Forschungsprojekt: Europäische Gasspeicherdaten als Signal für den TTF-Gaspreis, mit präregistriertem Live-Test.">
<style>
:root { --surface:#fcfcfb; --card:#ffffff; --text:#0b0b0b; --text2:#52514e; --muted:#7a7974;
        --grid:#e4e3df; --blue:#2a78d6; --orange:#eb6834; --aqua:#1baf7a; color-scheme: light; }
* { box-sizing: border-box; }
body { margin:0; background:var(--surface); color:var(--text);
       font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, Helvetica, Arial, sans-serif; }
main { max-width: 1080px; margin: 0 auto; padding: 40px 20px 60px; }
header h1 { font-size: 30px; line-height: 1.2; margin: 0 0 8px; letter-spacing: -0.01em; }
header .lead { font-size: 17px; color: var(--text2); margin: 0 0 10px; max-width: 760px; }
header .byline { color: var(--muted); font-size: 13px; margin: 0; }
h2 { font-size: 20px; margin: 44px 0 6px; }
h3 { font-size: 15px; margin: 0 0 2px; }
.section-lead { color: var(--text2); margin: 0 0 18px; max-width: 780px; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 26px; }
.tile { background: var(--card); border: 1px solid var(--grid); border-radius: 10px; padding: 14px 16px; }
.tile.wide { grid-column: 1 / -1; }
.tile-label { font-size: 12px; color: var(--text2); text-transform: uppercase; letter-spacing: .04em; }
.tile-value { font-size: 26px; font-weight: 650; margin: 4px 0 2px; font-variant-numeric: tabular-nums; }
.tile-sub { font-size: 13px; color: var(--muted); }
.pos { padding: 0 8px; border-radius: 6px; border: 1.5px solid currentColor; font-size: 22px; }
.card { background: var(--card); border: 1px solid var(--grid); border-radius: 10px; padding: 16px 18px 12px; margin-bottom: 14px; }
.card .sub { color: var(--text2); font-size: 13px; margin: 0 0 10px; }
.chart { position: relative; height: 300px; }
.chart.short { height: 240px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.findings { padding-left: 20px; margin: 0; }
.findings li { margin-bottom: 10px; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th { color: var(--text2); font-weight: 600; font-size: 12.5px; }
td.num, th.num { text-align: right; }
.muted { color: var(--muted); }
.note { color: var(--muted); font-size: 12.5px; margin: 8px 0 0; }
.placeholder { color: var(--text2); background: var(--surface); border: 1px dashed var(--grid);
               border-radius: 8px; padding: 26px; text-align: center; }
details { margin-top: 8px; font-size: 13px; color: var(--text2); }
details summary { cursor: pointer; }
.cols2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
ol.method { padding-left: 20px; margin: 0; } ol.method li { margin-bottom: 6px; }
ul.plain { padding-left: 20px; margin: 0; } ul.plain li { margin-bottom: 6px; }
footer { margin-top: 50px; padding-top: 16px; border-top: 1px solid var(--grid); color: var(--muted); font-size: 12.5px; }
footer a, main a { color: var(--blue); }
@media (max-width: 820px) {
  .tiles { grid-template-columns: 1fr 1fr; }
  .grid2, .cols2 { grid-template-columns: 1fr; }
  header h1 { font-size: 25px; }
}
</style>
</head>
<body>
<main>
<header>
  <h1>Sagen Gasspeicher den Gaspreis voraus?</h1>
  <p class="lead">Ein Forschungsprojekt mit Alternative Data: Europäische Gasspeicherstände und Wetterdaten
  als Signal für den TTF-Gaspreis. Getestet im Backtest 2018–2026 und seit dem __LIVE_START__ in einem
  vorab festgelegten Live-Test.</p>
  <p class="byline">__AUTHOR__ · __AFFILIATION__ · Aktualisiert am __UPDATED__</p>
</header>

<section>
  <div class="tiles">__TILES__</div>
</section>

<section>
  <h2>Live-Test</h2>
  <p class="section-lead">Jeden Werktag um 21:17 Uhr wird das Signal automatisch neu berechnet. Die Position gilt
  vom Schlusskurs des nächsten Handelstags bis zum Schlusskurs des darauffolgenden. Kosten sind nicht berücksichtigt.</p>
  <div class="card">
    <h3>Wert von 100 seit Start</h3>
    <p class="sub">Speicher-Regel im Vergleich zur Trend-Regel und zu „immer long“</p>
    __LIVE_CHART__
  </div>
  <div class="card">
    <h3>Letzte Signale</h3>
    __LIVE_TABLE__
  </div>
</section>

<section>
  <h2>Ergebnisse des Backtests</h2>
  <p class="section-lead">__BT_START__ bis __BT_END__, __BT_DAYS__ Handelstage. Die Signale nutzen nur Daten,
  die am jeweiligen Tag schon veröffentlicht waren.</p>
  <div class="card"><ul class="findings">__FINDINGS__</ul></div>

  <div class="card">
    <h3>Speicher-Abweichung vom 5-Jahres-Normalwert</h3>
    <p class="sub">Prozentpunkte, wöchentlich. Unter 0 (orange): knapper als üblich. Über 0 (blau): voller als üblich.</p>
    <div class="chart short"><canvas id="chStorage" aria-label="Speicher-Abweichung über die Zeit" role="img"></canvas></div>
  </div>
  <div class="card">
    <h3>TTF-Gaspreis, Kontraktwechsel bereinigt</h3>
    <p class="sub">Front-Month in EUR/MWh, logarithmische Skala. So hätte sich eine gehaltene Position entwickelt,
    ohne die Preissprünge beim Monatswechsel. Das Niveau entspricht deshalb nicht dem heutigen Marktpreis.</p>
    <div class="chart short"><canvas id="chPrice" aria-label="Bereinigter TTF-Preis über die Zeit" role="img"></canvas></div>
  </div>

  <div class="grid2">
    <div class="card">
      <h3>Rendite nach Speicherstand</h3>
      <p class="sub">Ø Preisveränderung der nächsten 20 Handelstage, Tage in fünf gleich grosse Gruppen sortiert</p>
      <div class="chart"><canvas id="chQuint" aria-label="Rendite nach Speicher-Fünftel" role="img"></canvas></div>
      <details><summary>Als Tabelle</summary>__QUINT_TABLE__</details>
    </div>
    <div class="card">
      <h3>Gleicher Trend, unterschiedlicher Speicher</h3>
      <p class="sub">Ø Preisveränderung der nächsten 20 Handelstage, nur Tage mit ähnlichem Preistrend verglichen</p>
      <div class="chart"><canvas id="chDouble" aria-label="Doppelsortierung nach Trend und Speicher" role="img"></canvas></div>
      <details><summary>Als Tabelle</summary>__DOUBLE_TABLE__</details>
    </div>
  </div>
  <div class="card">
    <h3>Trendkontrolle nach Phase</h3>
    __CORR_TABLE__
  </div>
</section>

<section>
  <h2>Gescheiterte Hypothesen</h2>
  <p class="section-lead">Was nicht funktioniert hat, gehört genauso zum Ergebnis.</p>
  <div class="cols2">
    <div class="card"><h3>Wetter als Signal</h3>
      <p>Ursprüngliche Annahme: Ist es kälter als üblich, steigt der Gaspreis. Kein Zusammenhang in keiner Phase.
      Wahrscheinlicher Grund: Der Markt handelt Wetterprognosen, das Wetter der letzten Tage ist längst eingepreist.</p></div>
    <div class="card"><h3>Regel „Speicher knapp UND kalt“</h3>
      <p>Die ursprünglich formulierte Handelsregel verlor über den ganzen Zeitraum __ORIG_RET__ pro Jahr.
      Die Variante mit Leerverkäufen hatte zwischendurch einen Verlust von __ORIG_MDD__.
      Das Wetter fügte nur Rauschen hinzu.</p></div>
  </div>
</section>

<section>
  <h2>Methode und Grenzen</h2>
  <div class="cols2">
    <div class="card"><h3>Vorgehen</h3>
      <ol class="method">
        <li>Daten laden und prüfen: Gasspeicher (GIE AGSI+), Temperaturen (Open-Meteo), TTF-Preis (Yahoo Finance).</li>
        <li>Signale bilden: Abweichung vom Durchschnitt derselben Kalendertage der letzten 5 Jahre, nur mit damals verfügbaren Daten.</li>
        <li>Preise bereinigen: Rendite am Tag des Kontraktwechsels auf null gesetzt.</li>
        <li>Testen nach Phasen (2018–20, Krise 2021–22, ab 2023) und mit einem Zufallstest, bei dem das Signal zeitlich verschoben wird.</li>
        <li>Trendkontrolle: Prüfen, ob der Speicher mehr aussagt als der bisherige Preistrend.</li>
        <li>Regel vorab schriftlich festlegen und an neuen Daten live testen.</li>
      </ol></div>
    <div class="card"><h3>Grenzen</h3>
      <ul class="plain">
        <li>Das Speichersignal bewegt sich langsam. Seit 2018 gab es nur wenige unabhängige Phasen.</li>
        <li>Die Handelsregel wurde nach Ansicht der Daten formuliert. Belastbar ist erst der Live-Test.</li>
        <li>Yahoo Finance ist eine inoffizielle Quelle, der Tag des Kontraktwechsels ist geschätzt.</li>
        <li>Keine Handelskosten. Tägliches Umschichten wäre in der Praxis teuer.</li>
        <li>Kein Anlagerat. Reines Forschungs- und Lernprojekt.</li>
      </ul></div>
  </div>
  <div class="card"><h3>Regeln des Live-Tests (festgelegt am __LIVE_START__)</h3>
    <ul class="plain">
      <li><strong>Speicher-Regel:</strong> Speicher knapper als normal: LONG. Voller als normal: SHORT.</li>
      <li><strong>Vergleich:</strong> Trend-Regel (Preistrend der letzten 60 Handelstage) und „immer long“.</li>
      <li><strong>Auswertung:</strong> Zwischenstand im Mai 2027, Hauptauswertung im November 2027. Als bestätigt gilt
      die Speicher-Regel, wenn sie nach 12 Monaten im Plus liegt, besser abschneidet als die Trend-Regel und öfter richtig als falsch liegt.
      Auch ein negatives Ergebnis wird veröffentlicht.</li>
    </ul></div>
</section>

<footer>
  Datenquellen: <a href="https://agsi.gie.eu">GIE AGSI+</a> (Gas Infrastructure Europe),
  <a href="https://open-meteo.com">Open-Meteo.com</a> (CC BY 4.0), Yahoo Finance (TTF=F).
  Umsetzung in Python, mit KI-Unterstützung (Claude). __REPO_LINK__
</footer>
</main>

<script src="assets/chart.umd.min.js"></script>
<script>
const DATA = __DATA__;
const C = { blue:'#2a78d6', orange:'#eb6834', aqua:'#1baf7a', text:'#0b0b0b', text2:'#52514e',
            grid:'#e4e3df', surface:'#ffffff', seq:['#184f95','#3987e5','#9ec5f4'] };
Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
Chart.defaults.font.size = 12;
Chart.defaults.color = C.text2;
Chart.defaults.borderColor = C.grid;
Chart.defaults.maintainAspectRatio = false;
Chart.defaults.plugins.legend.align = 'start';
Chart.defaults.plugins.legend.labels.boxWidth = 12;
Chart.defaults.plugins.legend.labels.boxHeight = 12;
Chart.defaults.plugins.tooltip.backgroundColor = '#0b0b0b';
Chart.defaults.plugins.tooltip.padding = 10;
Chart.defaults.plugins.tooltip.cornerRadius = 6;

const fmtPct = (v, d=1) => v == null ? '–' : (v > 0 ? '+' : '') + v.toFixed(d).replace('-', '−') + ' %';
const fmtNum = (v, d=1) => v == null ? '–' : (v > 0 ? '+' : '') + v.toFixed(d).replace('-', '−');
const dmy = s => { const [y, m, d] = s.split('-'); return d + '.' + m + '.' + y; };
const monthYear = s => new Date(s + 'T00:00:00').toLocaleDateString('de-CH', { month: 'short', year: 'numeric' });
const zeroGrid = { color: c => (c.tick && c.tick.value === 0) ? C.text2 : C.grid };
// Jahreszahl nur an der ersten Woche jedes Jahres anzeigen
// (auf schmalen Bildschirmen nur jedes zweite Jahr)
const timeX = labels => ({ ticks: { autoSkip: false, maxRotation: 0,
  callback: function (v) {
    const y = labels[v].slice(0, 4);
    const newYear = v === 0 || y !== labels[v - 1].slice(0, 4);
    const step = this.chart.width < 600 ? 2 : 1;
    return newYear && (+y % step === 0) ? y : null;
  } },
  grid: { display: false } });
const lineBase = { borderWidth: 2, pointRadius: 0, pointHoverRadius: 4, tension: 0 };
const indexHover = { mode: 'index', intersect: false };

// Speicher-Abweichung
(() => {
  const s = DATA.bt.series;
  new Chart(document.getElementById('chStorage'), {
    type: 'line',
    data: { labels: s.dates, datasets: [{ ...lineBase, label: 'Speicher-Abweichung', data: s.storage_dev,
      borderColor: C.text2, borderWidth: 1.5,
      fill: { target: 'origin', above: 'rgba(42,120,214,0.18)', below: 'rgba(235,104,52,0.22)' } }] },
    options: { interaction: indexHover, plugins: { legend: { display: false },
      tooltip: { callbacks: { title: i => 'Woche bis ' + dmy(i[0].label),
                              label: i => fmtNum(i.raw) + ' Prozentpunkte' } } },
      scales: { x: timeX(s.dates), y: { grid: zeroGrid, title: { display: true, text: 'Prozentpunkte' } } } }
  });
})();

// Preis
(() => {
  const s = DATA.bt.series;
  new Chart(document.getElementById('chPrice'), {
    type: 'line',
    data: { labels: s.dates, datasets: [{ ...lineBase, label: 'TTF bereinigt', data: s.price_adj, borderColor: C.blue }] },
    options: { interaction: indexHover, plugins: { legend: { display: false },
      tooltip: { callbacks: { title: i => 'Woche bis ' + dmy(i[0].label),
        label: i => 'bereinigt: ' + i.raw.toFixed(2) + '   (Marktpreis: ' +
                    (s.close[i.dataIndex] != null ? s.close[i.dataIndex].toFixed(2) : '–') + ' EUR/MWh)' } } },
      scales: { x: timeX(s.dates), y: { type: 'logarithmic', grid: { color: C.grid },
        ticks: { callback: v => [2,5,10,20,50,100,200].includes(v) ? v : '' } } } }
  });
})();

// Fünftel
(() => {
  const q = DATA.bt.quintiles, cols = DATA.bt.periods.slice(0, 3), colors = [C.blue, C.orange, C.aqua];
  const labels = ['Q1 knapp', 'Q2', 'Q3', 'Q4', 'Q5 voll'];
  new Chart(document.getElementById('chQuint'), {
    type: 'bar',
    data: { labels, datasets: cols.map((p, k) => ({ label: p, backgroundColor: colors[k], borderRadius: 4,
      data: [0,1,2,3,4].map(r => { const v = q.values[r][q.cols.indexOf(p)]; return v == null ? null : v * 100; }) })) },
    options: { plugins: { tooltip: { callbacks: { label: i => i.dataset.label + ': ' + fmtPct(i.raw) } } },
      datasets: { bar: { categoryPercentage: 0.8, barPercentage: 0.92 } },
      scales: { x: { grid: { display: false } }, y: { grid: zeroGrid, ticks: { callback: v => v + ' %' } } } }
  });
})();

// Doppelsortierung
(() => {
  const d = DATA.bt.double_sort, groups = ['knapp', 'mittel', 'voll'];
  new Chart(document.getElementById('chDouble'), {
    type: 'bar',
    data: { labels: d.rows, datasets: groups.map((g, k) => ({ label: 'Speicher ' + g, backgroundColor: C.seq[k],
      borderRadius: 4, data: d.values.map(row => row[d.cols.indexOf(g)] * 100) })) },
    options: { plugins: { tooltip: { callbacks: { label: i => i.dataset.label + ': ' + fmtPct(i.raw) } } },
      datasets: { bar: { categoryPercentage: 0.8, barPercentage: 0.92 } },
      scales: { x: { grid: { display: false } }, y: { grid: zeroGrid, ticks: { callback: v => v + ' %' } } } }
  });
})();

// Live-Kurve
(() => {
  const el = document.getElementById('chLive');
  if (!el || !DATA.live || !DATA.live.equity) return;
  const e = DATA.live.equity;
  const ds = [['Speicher-Regel', e.speicher, C.blue], ['Trend-Regel', e.trend, C.orange], ['Immer long', e.long, C.aqua]];
  new Chart(el, {
    type: 'line',
    data: { labels: e.dates, datasets: ds.map(([l, v, c]) => ({ ...lineBase, label: l, data: v, borderColor: c, backgroundColor: c })) },
    options: { interaction: indexHover,
      plugins: { tooltip: { callbacks: { title: i => 'Ausstieg ' + dmy(i[0].label),
                                         label: i => i.dataset.label + ': ' + i.raw.toFixed(1) } } },
      scales: { x: { ticks: { maxTicksLimit: 8, maxRotation: 0, callback: v => dmy(e.dates[v]).slice(0, 5) },
                     grid: { display: false } },
                y: { grid: { color: c => (c.tick && c.tick.value === 100) ? C.text2 : C.grid } } } }
  });
})();
</script>
</body>
</html>
"""


def small_table(rows, cols, values, scale=1.0):
    head = "".join(f'<th class="num">{c}</th>' for c in cols)
    body = "".join(
        f"<tr><td>{r}</td>" + "".join(f'<td class="num">{pct(v * scale) if v is not None else "–"}</td>'
                                      for v in vals) + "</tr>"
        for r, vals in zip(rows, values))
    return f'<div class="table-wrap"><table><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def build():
    if not BACKTEST_JSON.exists():
        sys.exit("docs/backtest.json fehlt. Einmalig lokal 'python dashboard.py --backtest' ausführen.")
    bt = json.loads(BACKTEST_JSON.read_text(encoding="utf-8"))
    live = live_data()

    if live and live["equity"]:
        live_chart = '<div class="chart"><canvas id="chLive" aria-label="Live-Ergebnis seit Start" role="img"></canvas></div>'
    else:
        live_chart = ('<div class="placeholder">Der Live-Test läuft seit dem ' + LIVE_START +
                      '. Die Kurve erscheint, sobald mehrere Tage ausgewertet sind.</div>')

    q, d = bt["quintiles"], bt["double_sort"]
    repo = f'Code: <a href="{REPO_URL}">{REPO_URL.replace("https://", "")}</a>' if REPO_URL else ""
    html = TEMPLATE
    replacements = {
        "__AUTHOR__": AUTHOR,
        "__AFFILIATION__": AFFILIATION,
        "__LIVE_START__": LIVE_START,
        "__UPDATED__": datetime.now(TZ).strftime("%d.%m.%Y"),
        "__TILES__": render_tiles(live),
        "__LIVE_CHART__": live_chart,
        "__LIVE_TABLE__": render_live_table(live) or '<p class="muted">Noch keine Signale.</p>',
        "__BT_START__": dmy(bt["meta"]["start"]),
        "__BT_END__": dmy(bt["meta"]["end"]),
        "__BT_DAYS__": f'{bt["meta"]["days"]:,}'.replace(",", "'"),
        "__FINDINGS__": render_findings(bt),
        "__QUINT_TABLE__": small_table(q["rows"], q["cols"], q["values"]),
        "__DOUBLE_TABLE__": small_table(d["rows"], d["cols"], d["values"]),
        "__CORR_TABLE__": render_corr_table(bt),
        "__ORIG_RET__": pct(abs(bt["rules"]["orig_rule_ann_return"]), 0, signed=False),
        "__ORIG_MDD__": pct(abs(bt["rules"]["orig_rule_ls_mdd"]), 0, signed=False),
        "__REPO_LINK__": repo,
    }
    for k, v in replacements.items():
        html = html.replace(k, str(v))
    data_json = json.dumps(clean({"bt": bt, "live": live}), ensure_ascii=False).replace("</", "<\\/")
    html = html.replace("__DATA__", data_json)

    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    if not (DOCS / "assets" / "chart.umd.min.js").exists():
        print("WARNUNG: docs/assets/chart.umd.min.js fehlt, die Grafiken werden nicht angezeigt.")
    print(f"Dashboard gebaut: {(DOCS / 'index.html').relative_to(ROOT)}")


if __name__ == "__main__":
    if "--backtest" in sys.argv:
        export_backtest()
    build()
