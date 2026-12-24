"""Signal-Dashboard: Kaufen ab 3 von 4 Stimmen, mit drei Kurszielen."""
import json
import xml.etree.ElementTree as ET
from io import StringIO
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

FRAMES = {"15 Minuten": ("15m", "60d", "15min"),
          "1 Stunde": ("1h", "730d", "1h"),
          "1 Tag": ("1d", "5y", "1D")}
NEEDED = 3


@st.cache_data(ttl=300, show_spinner="Kurse werden geladen")
def load(symbol, label):
    interval, period, length = FRAMES[label]
    df = yf.Ticker(symbol).history(period=period, interval=interval)
    if df.empty:
        return df, 0
    df.index = df.index.tz_convert("UTC")
    closed = int((df.index + pd.Timedelta(length) <= pd.Timestamp.now(tz="UTC")).sum())
    return df, closed


@st.cache_data(ttl=600, show_spinner=False)
def eur_rate():
    """Wie viele Dollar ein Euro kostet."""
    return float(yf.Ticker("EURUSD=X").history(period="5d")["Close"].dropna().iloc[-1])


def unit():
    # \$ verhindert, dass Streamlit Text als Formel darstellt.
    return "€" if st.session_state.get("waehrung") == "Euro" else "\\$"


def divisor():
    return eur_rate() if st.session_state.get("waehrung") == "Euro" else 1.0


def indicators(df, volume_filter=False):
    d = df.copy()
    close = d["Close"]
    d["Schnitt 20"] = close.rolling(20).mean()
    d["Schnitt 50"] = close.rolling(50).mean()

    change = close.diff()
    up = change.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
    down = (-change.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14).mean()
    rsi = 100 * up / (up + down)

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    line = macd.ewm(span=9, adjust=False).mean()

    buy = ((d["Schnitt 20"] > d["Schnitt 50"]).astype(int) + (rsi < 30).astype(int)
           + (macd > line).astype(int)
           + (close > d["High"].rolling(20).max().shift(1)).astype(int))
    sell = ((d["Schnitt 20"] < d["Schnitt 50"]).astype(int) + (rsi > 70).astype(int)
            + (macd < line).astype(int)
            + (close < d["Low"].rolling(20).min().shift(1)).astype(int))

    prev = close.shift(1)
    d["ATR"] = pd.concat([d["High"] - d["Low"], (d["High"] - prev).abs(),
                          (d["Low"] - prev).abs()], axis=1).max(axis=1).rolling(14).mean()

    d["Kauf"] = buy >= NEEDED
    if volume_filter:
        d["Kauf"] &= d["Volume"] > d["Volume"].rolling(20).mean().shift(1)
    d["Verkauf"] = sell >= NEEDED
    d["Stimmen Kauf"] = buy
    d["Stimmen Verkauf"] = sell
    return d


STRATEGIES = {"Trend": "3 von 4 Bausteinen (wie bisher).",
              "Boden": "RSI war niedrig, Kurs war nahe am Tief und erholt sich erstmals.",
              "Fibonacci / Elliott": "Vereinfacht: nach Welle 1 (Anstieg) fällt Welle 2 "
                                     "um 38,2 bis 61,8 % zurück, Kauf bei Erholung für Welle 3."}


def swings(d, k=3):
    """Zickzack nur mit Vergangenheit: Start und Ende von Welle 1, Tief von Welle 2."""
    nan = float("nan")
    up, extreme, last_low, w0, w1, rows = True, d["High"].iloc[0], None, nan, nan, []
    for high, low, atr in zip(d["High"], d["Low"], d["ATR"]):
        if atr == atr:
            if up:
                if high > extreme:
                    extreme = high
                elif extreme - low >= k * atr:
                    if last_low is not None:
                        w0, w1 = last_low, extreme
                    up, extreme = False, low
            elif low < extreme:
                extreme = low
            elif high - extreme >= k * atr:
                last_low, up, extreme, w0, w1 = extreme, True, high, nan, nan
        rows.append((w0, w1, nan if up else extreme))
    return pd.DataFrame(rows, columns=["W0", "W1", "W2"], index=d.index)


def apply_strategy(d, strategy):
    """Setzt Kaufsignal und die Marke, unter der die Idee ungültig ist."""
    d["Aus"] = float("nan")
    if strategy == "Trend":
        return d
    recovery = (d["Close"] > d["High"].shift(1)) & (d["Close"] > d["Open"])
    if strategy == "Boden":
        change = d["Close"].diff()
        up = change.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
        down = (-change.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14).mean()
        oversold = (100 * up / (up + down)).rolling(5).min() < 35
        floor = d["Low"].rolling(20).min()
        near = (d["Low"] - floor).rolling(5).min() <= 0.5 * d["ATR"]
        buy, d["Aus"] = oversold & near & recovery, floor
    else:
        d = d.join(swings(d))
        size = d["W1"] - d["W0"]
        back = (d["W1"] - d["W2"]) / size
        buy = back.between(0.382, 0.618) & recovery
        d["Aus"] = d["W0"]
        for n, factor in enumerate((1.0, 1.618, 2.618), 1):
            d[f"Z{n}"] = d["W2"] + factor * size
        buy &= d["Close"] < d["Z1"]
    d["Kauf"] = buy
    d["Verkauf"] = False
    return d


def targets(d, i, entry=None):
    """Drei Ziele über dem Einstieg: frühere Hochpunkte, sonst Schwankung."""
    atr = d["ATR"].iloc[i]
    entry = d["Close"].iloc[i] if entry is None else entry
    highs = d["High"].iloc[max(0, i - 250):i + 1]
    # Hochpunkt: höher als je 5 Kerzen davor und danach (nur Vergangenheit).
    peaks = highs[highs == highs.rolling(11, center=True).max()]
    found = []
    for level in sorted(peaks):
        if level >= (found[-1] if found else entry) + 0.5 * atr:
            found.append(level)
        if len(found) == 3:
            break
    while len(found) < 3:
        found.append((found[-1] if found else entry) + 1.5 * atr)
    return found


def replay(d, closed):
    """Spielt die Kerzen durch: Wann gekauft, welches Ziel, wann verkauft?"""
    position, history = None, []
    for i in range(50, len(d)):
        candle, done = d.iloc[i], i < closed
        event = ""
        if position:
            reached = sum(candle["High"] >= t for t in position["ziele"])
            if reached > position["erreicht"]:
                position["erreicht"] = reached
                event = f"Verkaufen: Ziel {reached} erreicht"
            if done and candle["Verkauf"]:
                event = "Verkaufen: Signal dreht"
            elif done and candle["Close"] < position["aus"]:
                event = "Verkaufen: Signal ungültig"
            if event:
                price = (candle["Close"] if "Signal" in event
                         else position["ziele"][reached - 1])
                history.append((d.index[i], event, round(float(price), 2)))
            if reached == 3 or "Signal" in event:
                position = None
        # Neuer Kauf nur bei neu auftretendem Signal und ohne offene Position.
        elif done and candle["Kauf"] and not d["Kauf"].iloc[i - 1]:
            position = {"einstieg": candle["Close"], "atr": candle["ATR"],
                        "aus": candle["Aus"],
                        "ziele": ([candle["Z1"], candle["Z2"], candle["Z3"]]
                                  if "Z1" in d else targets(d, i)), "erreicht": 0, "seit": i}
            event = "Kaufen"
            history.append((d.index[i], event, round(float(candle["Close"]), 2)))
    return position, history


def status(d, closed, position, history):
    """Text für jetzt: Ereignisse der letzten fertigen oder laufenden Kerze."""
    if history and history[-1][0] >= d.index[closed - 1]:
        return history[-1][1]
    if position:
        n = position["erreicht"]
        return f"Halten (Ziel {n} war erreicht)" if n else "Halten"
    return "Abwarten"


def buy_levels(d, closed, strategy):
    """Beobachtungsmarken für einen neuen Kauf, je nach Strategie."""
    i = closed - 1
    last, window = d.iloc[i], d.iloc[closed - 20:closed]
    if strategy == "Fibonacci / Elliott":
        size = last["W1"] - last["W0"]
        if not (size > 0 and last["W2"] > last["W0"] and last["Close"] < last["Z1"]):
            return "Gerade kein passendes Wellenmuster. Abwarten.", None
        top, bottom = last["W1"] - 0.382 * size, last["W1"] - 0.618 * size
        if last["W2"] < bottom:
            return "Korrektur tiefer als 61,8 %. Abwarten.", None
        text = (f"Kaufzone {bottom:.2f} bis {top:.2f} {unit()}, erst bei Erholung. "
                f"Ungültig unter {last['W0']:.2f} {unit()}. Die Ziele sind vorläufig.")
        return text, {"Verkauf 1": last["Z1"], "Verkauf 2": last["Z2"], "Verkauf 3": last["Z3"]}
    if strategy == "Boden":
        price = window["Low"].min()
        text = (f"Kurs nahe {price:.2f} {unit()} beobachten und erst kaufen, wenn die "
                "App \u201eKaufen\u201c meldet.")
    else:
        price = window["High"].max()
        text = (f"Steigt der Kurs über {price:.2f} {unit()}, auf das Signal "
                "\u201eKaufen\u201c achten.")
    t = targets(d, i, price)
    return text, {"Verkauf 1": t[0], "Verkauf 2": t[1], "Verkauf 3": t[2]}


@st.cache_data(ttl=600, show_spinner=False)
def get(url):
    answer = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    answer.raise_for_status()
    return answer.text


def extra_sources(symbol, price):
    """Zusatzinfos. Sie ändern die Signale nicht."""
    st.subheader(f"Zusatzinfos zu {symbol}")
    crypto = symbol.endswith("-USD")
    if crypto:
        try:
            other = float(pd.read_json(StringIO(get(
                f"https://api.exchange.coinbase.com/products/{symbol}/ticker")),
                typ="series")["price"]) / divisor()
            st.write(f"Coinbase: {other:.2f} {unit()} (Abweichung zu Yahoo "
                     f"{(price / other - 1) * 100:+.2f} %)")
        except Exception:
            st.write("Coinbase: gerade nicht abrufbar.")
        try:
            mood = json.loads(get("https://api.alternative.me/fng/"))["data"][0]
            st.write(f"Krypto-Stimmung (Fear & Greed, alternative.me): "
                     f"{mood['value']} von 100, {mood['value_classification']}")
        except Exception:
            st.write("Krypto-Stimmung: gerade nicht abrufbar.")
    else:
        try:
            date = yf.Ticker(symbol).calendar["Earnings Date"][0]
            st.write(f"Nächste Quartalszahlen: {date:%d.%m.%Y} "
                     "(um diesen Termin sind Kurssprünge häufig)")
        except Exception:
            st.write("Termin der Quartalszahlen: nicht verfügbar.")
    try:
        name = symbol.replace("-USD", " Kryptowährung") if crypto else symbol + " Aktie"
        feed = ET.fromstring(get("https://news.google.com/rss/search?q="
                                 f"{quote(name)}&hl=de&gl=DE&ceid=DE:de"))
        st.write("**Aktuelle Meldungen (Google News)**")
        for item in feed.findall(".//item")[:6]:
            title = item.findtext("title", "").replace("[", "(").replace("]", ")")
            st.markdown(f"- [{title}]({item.findtext('link')})")
    except Exception:
        st.write("Meldungen: gerade nicht abrufbar.")


NAMES = {"BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "LINK-USD": "Chainlink",
         "AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia",
         "NVO": "Novo Nordisk", "NKE": "Nike", "GOOGL": "Alphabet",
         "O": "Realty Income", "MCD": "McDonald's", "TSLA": "Tesla",
         "SPCX": "SpaceX"}


def plan(d, closed, position, use_stop, factor, strategy):
    """Wenn-dann-Plan nach den Regeln. Keine Vorhersage."""
    st.subheader("Was du laut Regeln tun kannst")
    if position:
        offen = [t for t in position["ziele"][position["erreicht"]:]]
        st.write("Die App führt eine offene Position seit "
                 f"{position['einstieg']:.2f} {unit()}.")
        for t in offen:
            st.write(f"- Steigt der Kurs auf **{t:.2f} {unit()}**: verkaufen (Kursziel).")
        if strategy == "Trend":
            st.write("- Melden 3 von 4 Bausteinen fallende Kurse: verkaufen.")
        else:
            st.write(f"- Schließt der Kurs unter {position['aus']:.2f} {unit()}: verkaufen.")
        if use_stop:
            st.write(f"- Stop-Loss-Marke: {position['einstieg'] - factor * position['atr']:.2f} {unit()}")
    else:
        text, goals = buy_levels(d, closed, strategy)
        st.write(text)
        if goals:
            st.dataframe(pd.DataFrame([goals]).round(2), hide_index=True)


def analysts(symbol):
    if symbol.endswith("-USD"):
        return
    try:
        a = yf.Ticker(symbol).analyst_price_targets
        a = {k: a[k] / divisor() for k in ("low", "mean", "high")}
        st.write(f"**Analysten-Kursziele (Yahoo):** tief {a['low']:.2f} {unit()}, "
                 f"Mittel {a['mean']:.2f} {unit()}, hoch {a['high']:.2f} {unit()}. "
                 "Das sind Schätzungen, meist für etwa 12 Monate.")
    except Exception:
        st.write("Analysten-Kursziele: nicht verfügbar.")


def color(value):
    if pd.isna(value):
        return ""
    strength = min(abs(value) / 15, 1) * 0.8 + 0.1
    rgb = "22,163,74" if value >= 0 else "220,38,38"
    return f"background-color: rgba({rgb},{strength:.2f})"


def heatmap(symbols):
    rows = []
    for symbol in [s for s in symbols if s.endswith("-USD")]:
        try:
            close = load(symbol, "1 Tag")[0]["Close"]
            rows.append({"Krypto": NAMES.get(symbol, symbol),
                         **{name: (close.iloc[-1] / close.iloc[-1 - n] - 1) * 100
                            for name, n in (("24 Std. %", 1), ("7 Tage %", 7),
                                            ("30 Tage %", 30))}})
        except Exception:
            st.warning(f"{symbol}: keine Daten für die Heatmap.")
    if rows:
        table = pd.DataFrame(rows).set_index("Krypto")
        st.dataframe(table.style.map(color).format("{:+.1f}"))
        st.caption("Grün: gestiegen, Rot: gefallen. Je kräftiger, desto stärker. "
                   "Tageswerte nach UTC.")


@st.fragment(run_every="5min")
def alerts(symbols, label, volume_filter):
    """Prüft alle drei Strategien und meldet neue Signale als Pop-up."""
    found = []
    for symbol in symbols:
        try:
            df, closed = load(symbol, label)
            if closed < 60:
                continue
            base = indicators(df, volume_filter)
            for strategy in STRATEGIES:
                d = apply_strategy(base.copy(), strategy)
                action = status(d, closed, *replay(d, closed))
                if action.startswith(("Kaufen", "Verkaufen")):
                    key = f"{symbol}|{strategy}|{label}|{action}|{d.index[closed - 1]}"
                    found.append((key, f"**{NAMES.get(symbol, symbol)}**: {action} ({strategy})"))
        except Exception:
            continue  # Die Warnung erscheint schon weiter unten.

    seen = st.session_state.setdefault("gemeldet", set())
    new = [(key, text) for key, text in found if key not in seen]
    if new:
        st.toast("  \n".join(text for _, text in new),
                 icon="\U0001F514", duration="infinite")
        seen.update(key for key, _ in new)

    st.subheader("Neue Signale (alle Strategien)")
    if found:
        for _, text in found:
            st.markdown(f"- {text}")
    else:
        st.write("Gerade kein Kauf- oder Verkaufssignal.")
    st.caption(f"Zuletzt geprüft: {pd.Timestamp.now(tz='Europe/Berlin'):%H:%M} Uhr. "
               "Die Prüfung läuft alle 5 Minuten, solange das Dashboard offen ist.")


def main():
    st.set_page_config(page_title="Signal-Dashboard", layout="wide")
    st.title("Signal-Dashboard")
    st.radio("Währung", ["Dollar", "Euro"], horizontal=True, key="waehrung")
    try:
        rate = divisor()
    except Exception:
        st.error("Wechselkurs nicht abrufbar. Bitte auf Dollar umschalten.")
        return
    if rate != 1:
        st.caption(f"Alle Preise zum aktuellen Kurs umgerechnet: 1 € = {rate:.4f} US-Dollar.")
    strategy = st.radio("Strategie", list(STRATEGIES), horizontal=True, key="strategie")
    with st.sidebar:
        text = st.text_area("Werte (mit Komma trennen)", ", ".join(NAMES))
        label = st.selectbox("Zeitrahmen", list(FRAMES), index=2)
        volume_filter = st.toggle("Volumenfilter (nur für Käufe)")
        use_stop = st.toggle("Stop-Loss anzeigen", value=True)
        factor = st.slider("Stop-Abstand (mal ATR)", 1.0, 4.0, 2.0, 0.5,
                           disabled=not use_stop)
        if st.button("Kurse neu laden"):
            load.clear()

    symbols = [s.strip().upper() for s in text.split(",") if s.strip()]
    alerts(symbols, label, volume_filter)
    results = {}
    for symbol in symbols:
        try:
            df, closed = load(symbol, label)
            if closed < 60:
                st.warning(f"{symbol}: keine ausreichenden Daten.")
                continue
            df = df.copy()
            df[["Open", "High", "Low", "Close"]] = df.reindex(
                columns=["Open", "High", "Low", "Close"]) / rate
            d = apply_strategy(indicators(df, volume_filter), strategy)
            results[symbol] = (d, closed) + replay(d, closed)
        except Exception as error:
            st.warning(f"{symbol}: Kurse nicht abrufbar ({error}).")
    if not results:
        st.info("Trage links mindestens ein gültiges Kürzel ein.")
        return

    st.caption(f"Strategie {strategy}: {STRATEGIES[strategy]}")
    single, heat = st.tabs(["Aktien und Krypto", "Krypto-Heatmap"])
    with heat:
        heatmap(symbols)
    with single:
        chosen = st.radio("Wert anklicken", list(results), horizontal=True,
                          format_func=lambda s: NAMES.get(s, s))
        d, closed, position, history = results[chosen]
        action = status(d, closed, position, history)
        price = d["Close"].iloc[-1]
        box = (st.success if action == "Kaufen"
               else st.error if action.startswith("Verkaufen") else st.info)
        box(f"**{NAMES.get(chosen, chosen)}: {action}** (letzter Kurs {price:.2f} {unit()})")
        plan(d, closed, position, use_stop, factor, strategy)
        analysts(chosen)
        st.line_chart(d[["Close", "Schnitt 20", "Schnitt 50"]].tail(200))
        if history:
            st.subheader("Letzte Signale")
            table = pd.DataFrame(history, columns=["Kerze (UTC)", "Signal", "Kurs"])
            st.dataframe(table.tail(10).iloc[::-1], hide_index=True)
        extra_sources(chosen, price)

        st.subheader("Alle auf einen Blick")
        st.dataframe(pd.DataFrame(
            [{"Wert": NAMES.get(s, s), "Stand": status(*r), "Kurs": round(r[0]["Close"].iloc[-1], 2)}
             for s, r in results.items()]), hide_index=True)
    st.caption("Testversion ohne Backtest. Keine Vorhersage und keine "
               "Anlageempfehlung. Daten eventuell verzögert.")


if __name__ == "__main__":
    main()
