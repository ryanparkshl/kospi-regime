"""data/ohlc.csv -> docs/data.json (GitHub Pages용 4분면 페이지 데이터)"""
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

import kospi_regime as kr

DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT = os.environ.get("SITE_DIR", "docs")
WL = {250: "1년", 500: "2년", 756: "3년"}
ORDER = ["상승·저변동", "상승·고변동", "하락·고변동", "하락·저변동"]


def row(i, r, k):
    return [i.strftime("%Y-%m-%d"), round(float(r["close"]), 2), round(float(r[f"{k}_atr_pct"]), 3),
            round(float(r[f"{k}_disp_pct"]), 2), round(float(r[f"{k}_z_trend"]), 3), round(float(r[f"{k}_z_vol"]), 3)]


def build(ohlc: pd.DataFrame, cfg: kr.Config = kr.Config()) -> dict:
    ind = kr.compute_indicators(ohlc).set_index("date")
    strat = kr.compute_strategy(ind.reset_index(), cfg)
    close = ind["close"]
    pv = []
    for p in kr.PERSPECTIVES:
        k = p["key"]
        d = ind.dropna(subset=[f"{k}_z_trend", f"{k}_z_vol"])
        fwd = (close.shift(-p["fwd"]) / close - 1).reindex(d.index) * 100
        stats = []
        for q in ORDER:
            m = d[f"{k}_quad"] == q
            f = fwd[m].dropna()
            stats.append([q, int(m.sum()), round(m.mean() * 100, 1), round(float(f.mean()), 2) if len(f) else 0.0,
                          round(float(f.median()), 2) if len(f) else 0.0, round(float((f > 0).mean() * 100), 1) if len(f) else 0.0])
        wk = d.groupby(d.index.to_period("W-FRI")).tail(1)
        pv.append(dict(key=k, label=p["label"], ma=p["ma"], atr=p["atr"], W=None, window=p["window"], wl=WL[p["window"]],
                       ema=p["ema"], fwd=p["fwd"], first=d.index[0].strftime("%Y-%m-%d"), days=int(len(d)), stats=stats,
                       weekly=[row(i, r, k) for i, r in wk.iterrows()],
                       daily=[row(i, r, k) for i, r in d.iloc[-300:].iterrows()]))
    for v in pv:
        v.pop("W")
    srcs = [s for s in ohlc["source"].unique() if s != "base"]
    last_w = strat["weight"].dropna()
    meta = dict(peak=[close.idxmax().strftime("%Y-%m-%d"), float(close.max())],
                dd=round(float(close.iloc[-1] / close.max() - 1) * 100, 1),
                first=ohlc["date"].min().strftime("%Y-%m-%d"), last=ohlc["date"].max().strftime("%Y-%m-%d"),
                rows=int(len(ohlc)), sources=", ".join(srcs) if srcs else "온라인 출처",
                weight=round(float(last_w.iloc[-1]), 4) if len(last_w) else None,
                updated=datetime.now(kr.KST).strftime("%Y-%m-%d %H:%M"))
    return dict(meta=meta, pv=pv)


if __name__ == "__main__":
    ohlc = kr.load_ohlc(kr.FileStore(DATA_DIR))
    data = build(ohlc)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print("site data:", data["meta"])
