"""Signal-Dashboard: Kaufen ab 3 von 4 Stimmen, mit drei Kurszielen."""
import pandas as pd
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


def targets(d, i):
    """Drei Ziele über dem Einstieg: frühere Hochpunkte, sonst Schwankung."""
    entry, atr = d["Close"].iloc[i], d["ATR"].iloc[i]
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
            if event:
                price = (candle["Close"] if "Signal" in event
                         else position["ziele"][reached - 1])
                history.append((d.index[i], event, round(float(price), 2)))
            if reached == 3 or "Signal" in event:
                position = None
        # Neuer Kauf nur bei neu auftretendem Signal und ohne offene Position.
        elif done and candle["Kauf"] and not d["Kauf"].iloc[i - 1]:
            position = {"einstieg": candle["Close"], "atr": candle["ATR"],
                        "ziele": targets(d, i), "erreicht": 0, "seit": i}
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


def main():
    st.set_page_config(page_title="Signal-Dashboard", layout="wide")
    st.title("Signal-Dashboard")

    with st.sidebar:
        text = st.text_area("Werte (mit Komma trennen)",
                            "BTC-USD, ETH-USD, AAPL, MSFT, NVDA")
        label = st.selectbox("Zeitrahmen", list(FRAMES), index=2)
        volume_filter = st.toggle("Volumenfilter (nur für Käufe)")
        use_stop = st.toggle("Stop-Loss anzeigen", value=True)
        factor = st.slider("Stop-Abstand (mal ATR)", 1.0, 4.0, 2.0, 0.5,
                           disabled=not use_stop)
        if st.button("Kurse neu laden"):
            load.clear()

    results = {}
    for symbol in [s.strip().upper() for s in text.split(",") if s.strip()]:
        try:
            df, closed = load(symbol, label)
        except Exception as error:
            st.warning(f"{symbol}: Kurse nicht abrufbar ({error}).")
            continue
        if closed < 60:
            st.warning(f"{symbol}: keine ausreichenden Daten. Kürzel prüfen.")
            continue
        d = indicators(df, volume_filter)
        results[symbol] = (d, closed) + replay(d, closed)

    if not results:
        st.info("Trage links mindestens ein gültiges Kürzel ein.")
        return

    st.subheader("Was jetzt ansteht")
    for symbol, (d, closed, position, history) in results.items():
        action = status(d, closed, position, history)
        price = d["Close"].iloc[-1]
        message = f"**{symbol}: {action}** (letzter Kurs {price:.2f} $)"
        if position:
            ziele = ", ".join(f"{t:.2f}" for t in position["ziele"])
            message += (f"  \nEinstieg laut App {position['einstieg']:.2f}. "
                        f"Kursziele: {ziele}")
            if use_stop:
                stop = position["einstieg"] - factor * position["atr"]
                message += f". Stop-Loss: {stop:.2f}"
                if d["Low"].iloc[position["seit"] + 1:].min() <= stop:
                    message += " (wurde berührt)"
        box = (st.success if action == "Kaufen"
               else st.error if action.startswith("Verkaufen") else st.info)
        box(message)

    chosen = st.selectbox("Verlauf ansehen", list(results))
    d, closed, position, history = results[chosen]
    st.line_chart(d[["Close", "Schnitt 20", "Schnitt 50"]].tail(200))
    st.subheader("Letzte Signale")
    if history:
        table = pd.DataFrame(history, columns=["Kerze (UTC)", "Signal", "Kurs"])
        st.dataframe(table.tail(20).iloc[::-1], hide_index=True)
    else:
        st.write("Im geladenen Zeitraum gab es kein Signal.")
    st.caption("Testversion ohne Backtest. Kursziele sind Marken aus der "
               "Vergangenheit, keine Vorhersage. Daten von Yahoo Finance, "
               "eventuell verzögert. Keine Anlageempfehlung.")


if __name__ == "__main__":
    main()
