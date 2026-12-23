"""Signal-Dashboard: US-Aktien und Krypto, Signal ab 3 von 4 Stimmen."""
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
        return df
    df.index = df.index.tz_convert("UTC")
    # Nur abgeschlossene Kerzen, sonst kann ein Signal wieder verschwinden.
    return df[df.index + pd.Timedelta(length) <= pd.Timestamp.now(tz="UTC")]


def signals(df, volume_filter=False):
    d = df.copy()
    close = d["Close"]
    d["Schnitt 20"] = close.rolling(20).mean()
    d["Schnitt 50"] = close.rolling(50).mean()

    change = close.diff()
    up = change.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
    down = (-change.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14).mean()
    d["RSI"] = 100 * up / (up + down)

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    line = macd.ewm(span=9, adjust=False).mean()

    high20 = d["High"].rolling(20).max().shift(1)
    low20 = d["Low"].rolling(20).min().shift(1)

    d["Long-Stimmen"] = ((d["Schnitt 20"] > d["Schnitt 50"]).astype(int)
                         + (d["RSI"] < 30).astype(int)
                         + (macd > line).astype(int)
                         + (close > high20).astype(int))
    d["Short-Stimmen"] = ((d["Schnitt 20"] < d["Schnitt 50"]).astype(int)
                          + (d["RSI"] > 70).astype(int)
                          + (macd < line).astype(int)
                          + (close < low20).astype(int))

    prev_close = close.shift(1)
    true_range = pd.concat([d["High"] - d["Low"],
                            (d["High"] - prev_close).abs(),
                            (d["Low"] - prev_close).abs()], axis=1).max(axis=1)
    d["ATR"] = true_range.rolling(14).mean()

    enough_volume = pd.Series(True, index=d.index)
    if volume_filter:
        average = d["Volume"].rolling(20).mean().shift(1)
        enough_volume = d["Volume"] > average

    d["Signal"] = ""
    d.loc[(d["Long-Stimmen"] >= NEEDED) & enough_volume, "Signal"] = "Long"
    d.loc[(d["Short-Stimmen"] >= NEEDED) & enough_volume, "Signal"] = "Short"
    d.iloc[:50, d.columns.get_loc("Signal")] = ""
    return d


def main():
    st.set_page_config(page_title="Signal-Dashboard", layout="wide")
    st.title("Signal-Dashboard")

    with st.sidebar:
        text = st.text_area("Werte (mit Komma trennen)",
                            "BTC-USD, ETH-USD, AAPL, MSFT, NVDA")
        label = st.selectbox("Zeitrahmen", list(FRAMES), index=2)
        volume_filter = st.toggle("Volumenfilter")
        use_stop = st.toggle("Stop-Loss anzeigen", value=True)
        factor = st.slider("Stop-Abstand (mal ATR)", 1.0, 4.0, 2.0, 0.5,
                           disabled=not use_stop)
        if st.button("Kurse neu laden"):
            load.clear()

    symbols = [s.strip().upper() for s in text.split(",") if s.strip()]
    results, rows = {}, []
    for symbol in symbols:
        try:
            df = load(symbol, label)
        except Exception as error:
            st.warning(f"{symbol}: Kurse nicht abrufbar ({error}).")
            continue
        if len(df) < 60:
            st.warning(f"{symbol}: keine ausreichenden Daten. Kürzel prüfen.")
            continue
        d = signals(df, volume_filter)
        results[symbol] = d
        last = d.iloc[-1]
        row = {"Wert": symbol,
               "Signal": last["Signal"] or "Kein Signal",
               "Long-Stimmen": int(last["Long-Stimmen"]),
               "Short-Stimmen": int(last["Short-Stimmen"]),
               "Schlusskurs": round(last["Close"], 2),
               "Kerze begann (UTC)": d.index[-1].strftime("%d.%m.%Y %H:%M")}
        if use_stop:
            side = {"Long": -1, "Short": 1}.get(last["Signal"])
            row["Stop-Loss"] = (round(last["Close"] + side * factor * last["ATR"], 2)
                                if side else None)
        rows.append(row)

    if not rows:
        st.info("Trage links mindestens ein gültiges Kürzel ein.")
        return

    st.subheader("Aktueller Stand")
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    chosen = st.selectbox("Verlauf ansehen", list(results))
    d = results[chosen]
    st.line_chart(d[["Close", "Schnitt 20", "Schnitt 50"]].tail(200))
    st.subheader("Letzte Signale")
    # Nur der Beginn eines Signals, nicht jede Folgekerze.
    starts = d[(d["Signal"] != "") & (d["Signal"] != d["Signal"].shift(1))]
    if starts.empty:
        st.write("Im geladenen Zeitraum gab es kein Signal.")
    else:
        st.dataframe(starts[["Signal", "Close"]].tail(20).iloc[::-1])
    st.caption("Testversion ohne Backtest. Daten von Yahoo Finance, "
               "eventuell verzögert. Keine Anlageempfehlung.")


if __name__ == "__main__":
    main()
