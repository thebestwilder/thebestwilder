"""
OSRS GE Price Increase Screener
Fetches live data from the OSRS Wiki API and scores items likely to rise in price.
"""

import os
import subprocess
import sys
import requests
import pandas as pd
from datetime import datetime

HEADERS = {"User-Agent": "osrs-flipper-screener/1.0 (learning project)"}

API_BASE = "https://prices.runescape.wiki/api/v1/osrs"

# --- Tunable parameters ---
MIN_VOLUME_1H = 50          # Minimum hourly trade volume to be considered liquid
MIN_BUY_LIMIT = 10          # Skip items with tiny buy limits
TOP_N = 20                  # Number of top items to display
MIN_PRICE = 1_000           # Skip cheap junk items
MAX_PRICE = 500_000_000     # Skip ultra-rare items (too illiquid)


def fetch(endpoint: str) -> dict:
    url = f"{API_BASE}/{endpoint}"
    resp = requests.get(url, headers=HEADERS, timeout=10)
    resp.raise_for_status()
    return resp.json()


def load_mapping() -> pd.DataFrame:
    """Item metadata: name, buy limit, members flag."""
    data = fetch("mapping")
    df = pd.DataFrame(data)
    df = df.rename(columns={"id": "item_id"})
    df["item_id"] = df["item_id"].astype(int)
    return df[["item_id", "name", "limit", "members"]].set_index("item_id")


def load_latest() -> pd.DataFrame:
    """Current insta-buy / insta-sell prices."""
    data = fetch("latest")["data"]
    rows = []
    for item_id, prices in data.items():
        rows.append({
            "item_id": int(item_id),
            "buy_now": prices.get("high"),
            "sell_now": prices.get("low"),
            "buy_time": prices.get("highTime"),
            "sell_time": prices.get("lowTime"),
        })
    return pd.DataFrame(rows).set_index("item_id")


def load_timeseries(interval: str) -> pd.DataFrame:
    """
    Aggregated OHLC-style data.
    interval: '5m' or '1h'
    Returns avg price and volume per item.
    """
    data = fetch(interval)["data"]
    rows = []
    for item_id, d in data.items():
        rows.append({
            "item_id": int(item_id),
            f"avg_buy_{interval}": d.get("avgHighPrice"),
            f"avg_sell_{interval}": d.get("avgLowPrice"),
            f"volume_{interval}": (d.get("highPriceVolume", 0) or 0)
                                  + (d.get("lowPriceVolume", 0) or 0),
        })
    return pd.DataFrame(rows).set_index("item_id")


def build_dataset(mapping: pd.DataFrame, latest: pd.DataFrame,
                  ts_5m: pd.DataFrame, ts_1h: pd.DataFrame) -> pd.DataFrame:
    df = mapping.join(latest, how="inner")
    df = df.join(ts_5m, how="left")
    df = df.join(ts_1h, how="left")
    return df


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Must have a current price
    df = df[df["buy_now"].notna() & df["sell_now"].notna()]
    # Price range filter
    df = df[(df["buy_now"] >= MIN_PRICE) & (df["buy_now"] <= MAX_PRICE)]
    # Minimum buy limit
    df = df[df["limit"].fillna(0) >= MIN_BUY_LIMIT]
    # Minimum volume
    df = df[df["volume_1h"].fillna(0) >= MIN_VOLUME_1H]
    return df


def score_items(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Signal 1: Short-term momentum (5m avg vs 1h avg) ---
    # Price rising in last 5 minutes relative to the 1h average
    df["s_momentum"] = 0.0
    mask = df["avg_buy_5m"].notna() & df["avg_buy_1h"].notna() & (df["avg_buy_1h"] > 0)
    df.loc[mask, "s_momentum"] = (
        (df.loc[mask, "avg_buy_5m"] - df.loc[mask, "avg_buy_1h"])
        / df.loc[mask, "avg_buy_1h"]
    ).clip(-1, 1)

    # --- Signal 2: Volume spike (5m volume vs 1h volume, normalised to per-minute) ---
    # 5m window = 5 min, 1h window = 60 min -> compare per-minute rates
    df["s_volume_spike"] = 0.0
    mask = df["volume_5m"].notna() & df["volume_1h"].notna() & (df["volume_1h"] > 0)
    df.loc[mask, "s_volume_spike"] = (
        (df.loc[mask, "volume_5m"] / 5)
        / (df.loc[mask, "volume_1h"] / 60)
    ).clip(0, 10) / 10  # normalise to [0, 1]

    # --- Signal 3: Spread compression (narrowing spread = buying pressure) ---
    # A small buy/sell spread relative to price suggests demand
    df["spread"] = df["buy_now"] - df["sell_now"]
    df["s_spread"] = 0.0
    mask = df["buy_now"] > 0
    spread_ratio = (df.loc[mask, "spread"] / df.loc[mask, "buy_now"]).clip(0, 1)
    # Invert: tight spread = high score
    df.loc[mask, "s_spread"] = 1 - spread_ratio

    # --- Signal 4: Price near recent low (mean reversion potential) ---
    # buy_now vs 1h avg: if price is below the 1h avg, recovery is possible
    df["s_reversion"] = 0.0
    mask = df["avg_buy_1h"].notna() & (df["avg_buy_1h"] > 0)
    ratio = (df.loc[mask, "buy_now"] / df.loc[mask, "avg_buy_1h"]).clip(0.5, 1.5)
    # Score is highest when price is slightly below 1h avg (0.90–0.99 range)
    df.loc[mask, "s_reversion"] = (1.05 - ratio).clip(0, 0.15) / 0.15

    # --- Composite score ---
    df["score"] = (
        df["s_momentum"]    * 0.35 +
        df["s_volume_spike"] * 0.30 +
        df["s_spread"]      * 0.20 +
        df["s_reversion"]   * 0.15
    )

    return df


def print_results(df: pd.DataFrame) -> None:
    top = df.nlargest(TOP_N, "score")[
        ["name", "buy_now", "sell_now", "spread", "volume_1h",
         "s_momentum", "s_volume_spike", "s_spread", "s_reversion", "score"]
    ].copy()

    top["buy_now"] = top["buy_now"].apply(lambda x: f"{int(x):,}")
    top["sell_now"] = top["sell_now"].apply(lambda x: f"{int(x):,}")
    top["spread"] = top["spread"].apply(lambda x: f"{int(x):,}")
    top["volume_1h"] = top["volume_1h"].apply(lambda x: f"{int(x):,}")
    for col in ["s_momentum", "s_volume_spike", "s_spread", "s_reversion", "score"]:
        top[col] = top[col].apply(lambda x: f"{x:.3f}")

    top = top.rename(columns={
        "buy_now": "buy",
        "sell_now": "sell",
        "volume_1h": "vol_1h",
        "s_momentum": "momentum",
        "s_volume_spike": "vol_spike",
        "s_spread": "spread_score",
        "s_reversion": "reversion",
    })

    print(f"\n{'='*100}")
    print(f"  OSRS GE Price Increase Screener  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*100}")
    print(top.to_string(index=False))
    print(f"\nShowing top {TOP_N} items by composite score. Higher = more likely to rise.")
    print(f"Signals: momentum (35%) | vol_spike (30%) | spread_score (20%) | reversion (15%)")
    export_excel(top)


def export_excel(df: pd.DataFrame) -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"osrs_screener_{timestamp}.xlsx"
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Top Items")
        ws = writer.sheets["Top Items"]

        # Column widths
        col_widths = {"name": 30, "buy": 14, "sell": 14, "spread": 12,
                      "vol_1h": 12, "momentum": 11, "vol_spike": 11,
                      "spread_score": 13, "reversion": 11, "score": 10}
        for i, col in enumerate(df.columns, 1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = col_widths.get(col, 12)

        # Freeze header row
        ws.freeze_panes = "A2"

    print(f"\nSaved to: {path}")

    # Auto-open the file
    if sys.platform == "win32":
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.call(["open", path])
    else:
        subprocess.call(["xdg-open", path])


def run():
    print("Fetching data from OSRS Wiki API...")

    mapping = load_mapping()
    latest = load_latest()
    ts_5m = load_timeseries("5m")
    ts_1h = load_timeseries("1h")

    df = build_dataset(mapping, latest, ts_5m, ts_1h)
    df = apply_filters(df)
    df = score_items(df)

    print_results(df)


if __name__ == "__main__":
    run()
