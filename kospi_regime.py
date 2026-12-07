"""
KOSPI 국면(추세 x 변동성) 자동 업데이트 파이프라인

흐름: 저장소의 기존 일별 OHLC  +  온라인 신규 데이터 수집  ->  지표·국면·전략 비중 자체 산출  ->  저장소에 기록
실행 환경: Google Colab(대화형) / GitHub Actions(매일 자동) 공용

저장소(backend)
  - "sheets": Google 스프레드시트 (추천: 조회·공유가 쉽고 Colab/Actions 둘 다 접근 가능)
  - "files" : 폴더에 CSV 저장 (Colab에서는 Google Drive 폴더 지정)

산출 테이블
  ohlc        일별 시가·고가·저가·종가 + 출처(base/fdr/yfinance/pykrx)
  indicators  관점별(단기/중기/장기) ATR%, 이격도, 추세 z, 변동성 z, 국면
  strategy    4분면+단기+ATR 규칙 비중, 누적 성과(전략 / 단순 보유)
  summary     최신 상태 한 장 요약
  log         실행 기록
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

KST = timezone(timedelta(hours=9))
VERSION = "1.1.0"

# ---------------------------------------------------------------- 설정
PERSPECTIVES = [
    # key, 이름, 이동평균, ATR 기간, 표준화 창(거래일), EMA 평활, 이후 수익률 기간
    dict(key="s", label="단기", ma=20, atr=5, window=250, ema=3, fwd=5),
    dict(key="m", label="중기", ma=60, atr=10, window=500, ema=5, fwd=20),
    dict(key="l", label="장기", ma=200, atr=14, window=756, ema=10, fwd=63),
]
QUAD_NAMES = {"Q1": "상승·저변동", "Q2": "상승·고변동", "Q3": "하락·고변동", "Q4": "하락·저변동"}


@dataclass
class Config:
    backend: str = "sheets"            # "sheets" | "files"
    sheet_id: str = ""                 # backend="sheets"일 때 스프레드시트 ID
    data_dir: str = "./kospi_data"     # backend="files"일 때 저장 폴더
    market_close_kst: str = "15:45"    # 이 시각 이전 실행이면 당일 행은 장중 값이므로 저장하지 않음
    refetch_days: int = 7              # 최근 N일은 온라인 값으로 다시 받아 잠정치를 교정
    max_daily_move: float = 0.30       # 일간 변동이 이보다 크면 이상치로 경고
    base_tolerance: float = 0.003      # 기존 DB와 온라인 종가 차이 허용치(0.3%)
    cost: float = 0.001                # 전략 성과 계산용 한 방향 거래비용
    band: float = 0.05                 # 리밸런싱 밴드(5%p)
    q3_weight: float = 0.25            # 하락·고변동 기본 비중
    sources: list = field(default_factory=lambda: ["fdr", "yfinance", "pykrx"])


# ---------------------------------------------------------------- 기존 DB(CSV) 읽기
def read_base_csv(path: str) -> pd.DataFrame:
    """처음 한 번: 보유 중인 KOSPI 일별 CSV(첫 5열 = 일시, 시가, 고가, 저가, 종가)를 읽는다."""
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            raw = pd.read_csv(path, encoding=enc, usecols=[0, 1, 2, 3, 4], na_values=["N/A", "-", ""])
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("CSV 인코딩을 읽지 못했습니다.")
    raw.columns = ["date", "open", "high", "low", "close"]
    raw["date"] = pd.to_datetime(raw["date"].astype(str).str.strip(), errors="coerce")
    for c in ["open", "high", "low", "close"]:
        raw[c] = pd.to_numeric(raw[c].astype(str).str.replace(",", ""), errors="coerce")
    raw = raw.dropna(subset=["date", "close"]).drop_duplicates("date").sort_values("date")
    raw["source"] = "base"
    return clean_ohlc(raw.reset_index(drop=True))


def clean_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """고가·저가가 시가/종가 범위를 벗어나면 보정하고, 시가·고가·저가 결측은 종가로 채운다."""
    df = df.copy()
    for c in ["open", "high", "low"]:
        df[c] = df[c].fillna(df["close"])
    df["high"] = df[["high", "open", "close"]].max(axis=1)
    df["low"] = df[["low", "open", "close"]].min(axis=1)
    return df


# ---------------------------------------------------------------- 온라인 수집
def _fetch_fdr(start: str) -> pd.DataFrame:
    import FinanceDataReader as fdr
    d = fdr.DataReader("KS11", start)
    d = d.rename(columns=str.lower)[["open", "high", "low", "close"]]
    return d


def _fetch_yf(start: str) -> pd.DataFrame:
    import yfinance as yf
    d = yf.download("^KS11", start=start, auto_adjust=False, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d.rename(columns=str.lower)[["open", "high", "low", "close"]]
    return d


def _fetch_pykrx(start: str) -> pd.DataFrame:
    # pykrx는 KRX 로그인이 필요할 수 있음: 환경변수 KRX_ID, KRX_PW
    if not os.environ.get("KRX_ID"):
        raise RuntimeError("KRX_ID 환경변수가 없어 pykrx를 건너뜀")
    from pykrx import stock
    d = stock.get_index_ohlcv(start.replace("-", ""), datetime.now(KST).strftime("%Y%m%d"), "1001")
    d = d.rename(columns={"시가": "open", "고가": "high", "저가": "low", "종가": "close"})
    return d[["open", "high", "low", "close"]]


FETCHERS = {"fdr": _fetch_fdr, "yfinance": _fetch_yf, "pykrx": _fetch_pykrx}


def fetch_online(start: str, sources=None) -> tuple[pd.DataFrame, str, list]:
    """여러 출처를 차례로 시도해 첫 번째로 성공한 출처의 데이터를 돌려준다."""
    errors = []
    for name in sources or ["fdr", "yfinance", "pykrx"]:
        try:
            d = FETCHERS[name](start)
            d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
            d = d.apply(pd.to_numeric, errors="coerce").dropna(subset=["close"])
            if d.empty:
                raise RuntimeError("빈 응답")
            d = d.rename_axis("date").reset_index()
            d["source"] = name
            return clean_ohlc(d), name, errors
        except Exception as e:  # 다음 출처로
            errors.append(f"{name}: {type(e).__name__}: {e}"[:200])
    return pd.DataFrame(columns=["date", "open", "high", "low", "close", "source"]), "", errors


# ---------------------------------------------------------------- 병합·검증
def merge_ohlc(db: pd.DataFrame, new: pd.DataFrame, cfg: Config, now: datetime) -> tuple[pd.DataFrame, dict]:
    rep = dict(added=0, revised=0, skipped_intraday=False, base_max_diff_pct=None, warnings=[])
    if new.empty:
        return db, rep
    new = new.copy()
    # 장 마감 전이면 당일 행 제외
    hh, mm = map(int, cfg.market_close_kst.split(":"))
    today = pd.Timestamp(now.astimezone(KST).date())
    if now.astimezone(KST).time() < datetime(2000, 1, 1, hh, mm).time() and (new["date"] == today).any():
        new = new[new["date"] != today]
        rep["skipped_intraday"] = True
    # 기존 DB(base)와 겹치는 구간 비교: 출처 차이·척도 오류 감지
    ov = db.merge(new, on="date", suffixes=("", "_new"))
    if not ov.empty:
        base_ov = ov[ov["source"] == "base"]
        if not base_ov.empty:
            diff = (base_ov["close_new"] / base_ov["close"] - 1).abs().max()
            rep["base_max_diff_pct"] = round(float(diff) * 100, 3)
            if diff > cfg.base_tolerance:
                rep["warnings"].append(f"기존 DB와 온라인 종가 차이 최대 {diff*100:.2f}% (허용 {cfg.base_tolerance*100:.1f}%)")
    last = db["date"].max()
    cutoff = last - pd.Timedelta(days=cfg.refetch_days)
    # 온라인 출처로 저장된 최근 행은 새 값으로 교정 (base 행은 건드리지 않음)
    replace = new[(new["date"] > cutoff) & (new["date"] <= last)]
    replace = replace[replace["date"].isin(db.loc[db["source"] != "base", "date"])]
    if not replace.empty:
        old = db.set_index("date").loc[replace["date"], "close"]
        changed = (old.values != replace["close"].values).sum()
        rep["revised"] = int(changed)
        db = db[~db["date"].isin(replace["date"])]
    add = new[new["date"] > last]
    rep["added"] = int(len(add))
    out = pd.concat([db, replace, add], ignore_index=True).sort_values("date").reset_index(drop=True)
    # 이상치 경고
    r = out["close"].pct_change().abs()
    big = out.loc[(r > cfg.max_daily_move) & (out["date"] > cutoff), "date"]
    for d in big:
        rep["warnings"].append(f"{d.date()} 일간 변동 {r[out['date'] == d].iloc[0]*100:.1f}% (이상치 확인 필요)")
    return out, rep


# ---------------------------------------------------------------- 지표·국면 산출
def _quad(x: pd.Series, y: pd.Series) -> pd.Series:
    q = np.select([(x >= 0) & (y < 0), (x >= 0) & (y >= 0), (x < 0) & (y >= 0)], ["Q1", "Q2", "Q3"], "Q4")
    return pd.Series(np.where(x.isna() | y.isna(), None, q), index=x.index)


def compute_indicators(ohlc: pd.DataFrame) -> pd.DataFrame:
    k = ohlc.set_index("date").sort_index()
    pc = k["close"].shift()
    tr = pd.concat([k["high"] - k["low"], (k["high"] - pc).abs(), (k["low"] - pc).abs()], axis=1).max(axis=1)
    out = pd.DataFrame({"close": k["close"]})
    for p in PERSPECTIVES:
        key, W = p["key"], p["window"]
        atr_pct = tr.ewm(alpha=1 / p["atr"], adjust=False).mean() / k["close"] * 100
        disp = (k["close"] / k["close"].rolling(p["ma"]).mean() - 1) * 100

        def rz(s):
            return (s - s.rolling(W, min_periods=W).mean()) / s.rolling(W, min_periods=W).std()

        zt = rz(disp).ewm(span=p["ema"], adjust=False).mean()
        zv = rz(np.log(atr_pct)).ewm(span=p["ema"], adjust=False).mean()
        out[f"{key}_atr_pct"] = atr_pct
        out[f"{key}_disp_pct"] = disp
        out[f"{key}_z_trend"] = zt
        out[f"{key}_z_vol"] = zv
        out[f"{key}_quad"] = _quad(zt, zv).map(QUAD_NAMES)
    out["l_atr_med3y"] = out["l_atr_pct"].rolling(756, min_periods=756).median()
    return out.reset_index()


# ---------------------------------------------------------------- 전략 비중·성과
def compute_strategy(ind: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    d = ind.set_index("date")
    lq, sup = d["l_quad"], d["s_z_trend"] >= 0
    base = pd.Series(np.select(
        [lq == QUAD_NAMES["Q1"], lq == QUAD_NAMES["Q2"], lq == QUAD_NAMES["Q3"], lq == QUAD_NAMES["Q4"]],
        [np.where(sup, 1.0, 0.5), 1.0, cfg.q3_weight, np.where(sup, 0.5, 0.0)], np.nan), index=d.index)
    mult = (d["l_atr_med3y"] / d["l_atr_pct"]).clip(0, 1)
    target = (base * mult).clip(0, 1)
    held, cur = [], np.nan
    for v in target.values:  # 리밸런싱 밴드
        if np.isnan(v):
            held.append(np.nan); continue
        if np.isnan(cur) or abs(v - cur) > cfg.band or (v in (0.0, 1.0) and v != cur):
            cur = v
        held.append(cur)
    w = pd.Series(held, index=d.index)
    ret = d["close"].pct_change()
    wp = w.shift(1)
    strat_ret = (wp * ret - wp.diff().abs() * cfg.cost)
    valid = wp.notna()
    eq_s = (1 + strat_ret.where(valid, 0)).cumprod().where(valid)
    eq_b = (1 + ret.where(valid, 0)).cumprod().where(valid)
    return pd.DataFrame({
        "date": d.index, "close": d["close"].values, "long_quad": lq.values,
        "short_trend_up": sup.where(lq.notna()).values,
        "base_weight": base.values, "atr_mult": mult.values, "target_weight": target.values,
        "weight": w.values, "equity_strategy": eq_s.values, "equity_buyhold": eq_b.values,
        "dd_strategy_pct": ((eq_s / eq_s.cummax() - 1) * 100).values,
        "dd_buyhold_pct": ((eq_b / eq_b.cummax() - 1) * 100).values,
    })


def build_summary(ohlc, ind, strat, rep, source, errors, now) -> pd.DataFrame:
    i, s = ind.iloc[-1], strat.iloc[-1]
    rows = [
        ("기준일", str(pd.Timestamp(i["date"]).date())),
        ("종가", round(float(i["close"]), 2)),
        ("실행 시각(KST)", now.astimezone(KST).strftime("%Y-%m-%d %H:%M")),
        ("데이터 출처", source or "수집 실패(기존 데이터로 계산)"),
        ("이번 실행 추가 행", rep.get("added", 0)),
        ("이번 실행 교정 행", rep.get("revised", 0)),
    ]
    for p in PERSPECTIVES:
        k = p["key"]
        rows += [(f"{p['label']} 국면", i[f"{k}_quad"]),
                 (f"{p['label']} 추세 z ({p['ma']}일 이격도)", round(float(i[f"{k}_z_trend"]), 3)),
                 (f"{p['label']} 변동성 z (ATR{p['atr']})", round(float(i[f"{k}_z_vol"]), 3))]
    rows += [("규칙 기본 비중", s["base_weight"]), ("ATR 배수", round(float(s["atr_mult"]), 3)),
             ("규칙 목표 비중", round(float(s["target_weight"]), 4)), ("규칙 보유 비중(밴드 적용)", round(float(s["weight"]), 4)),
             ("경고", " | ".join(rep.get("warnings", []) + errors) or "없음"), ("버전", VERSION)]
    return pd.DataFrame(rows, columns=["항목", "값"])


# ---------------------------------------------------------------- 저장소
def _to_values(df: pd.DataFrame) -> list:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.strftime("%Y-%m-%d")
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(6)
    df = df.astype(object).where(df.notna(), "")
    rows = [[v.item() if isinstance(v, np.generic) else v for v in r] for r in df.values.tolist()]
    return [list(df.columns)] + rows


class SheetsStore:
    """Google 스프레드시트 저장소. Colab에서는 사용자 인증, Actions에서는 서비스 계정을 쓴다."""

    def __init__(self, sheet_id: str, gc=None):
        import gspread
        if gc is None:
            sa = os.environ.get("GCP_SA_JSON")
            if sa:
                gc = gspread.service_account_from_dict(json.loads(sa))
            else:  # Colab
                from google.colab import auth
                from google.auth import default
                auth.authenticate_user()
                creds, _ = default()
                gc = gspread.authorize(creds)
        self.sh = gc.open_by_key(sheet_id)

    def _ws(self, name, rows=100, cols=20):
        import gspread
        try:
            return self.sh.worksheet(name)
        except gspread.WorksheetNotFound:
            return self.sh.add_worksheet(name, rows=rows, cols=cols)

    def read(self, name: str) -> pd.DataFrame:
        import gspread
        try:
            # 서식이 적용된 표시값(예: 5,518.27) 대신 원래 값을 읽는다
            vals = self.sh.worksheet(name).get_values(value_render_option="UNFORMATTED_VALUE")
        except gspread.WorksheetNotFound:
            return pd.DataFrame()
        if len(vals) < 2:
            return pd.DataFrame()
        w = len(vals[0])
        rows = [(list(r) + [""] * w)[:w] for r in vals[1:]]
        return pd.DataFrame(rows, columns=vals[0]).astype(str)

    def write(self, name: str, df: pd.DataFrame, chunk: int = 5000):
        vals = _to_values(df)
        ws = self._ws(name, rows=len(vals) + 10, cols=len(vals[0]) + 1)
        ws.clear()
        ws.resize(rows=len(vals) + 10, cols=len(vals[0]) + 1)
        for i in range(0, len(vals), chunk):
            ws.update(range_name=f"A{i + 1}", values=vals[i:i + chunk], value_input_option="RAW")

    def append(self, name: str, row: list, header: list):
        ws = self._ws(name, rows=10, cols=len(header) + 1)
        if not ws.get_all_values():
            ws.append_row(header)
        ws.append_row(row, value_input_option="RAW")


class FileStore:
    """폴더 저장소(CSV). Colab에서는 /content/drive/MyDrive/... 를 지정하면 Google Drive에 남는다."""

    def __init__(self, data_dir: str):
        self.dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def _p(self, name):
        return os.path.join(self.dir, f"{name}.csv")

    def read(self, name: str) -> pd.DataFrame:
        p = self._p(name)
        return pd.read_csv(p, dtype=str, keep_default_na=False) if os.path.exists(p) else pd.DataFrame()

    def write(self, name: str, df: pd.DataFrame):
        vals = _to_values(df)
        pd.DataFrame(vals[1:], columns=vals[0]).to_csv(self._p(name), index=False, encoding="utf-8-sig")

    def append(self, name: str, row: list, header: list):
        p = self._p(name)
        new = pd.DataFrame([row], columns=header)
        new.to_csv(p, mode="a", header=not os.path.exists(p), index=False, encoding="utf-8-sig")


def open_store(cfg: Config, gc=None):
    return SheetsStore(cfg.sheet_id, gc) if cfg.backend == "sheets" else FileStore(cfg.data_dir)


def load_ohlc(store) -> pd.DataFrame:
    df = store.read("ohlc")
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["date", "open", "high", "low", "close", "source"]].sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------- 실행
def seed(store, base_csv: str) -> int:
    """최초 1회: 기존 CSV를 저장소 ohlc 테이블로 올린다."""
    df = read_base_csv(base_csv)
    store.write("ohlc", df)
    return len(df)


def run_update(cfg: Config, store=None, fetcher=fetch_online, now: datetime | None = None) -> dict:
    now = now or datetime.now(KST)
    store = store or open_store(cfg)
    db = load_ohlc(store)
    if db.empty:
        raise RuntimeError("저장소에 ohlc가 없습니다. 먼저 seed(store, '기존CSV경로')를 실행하세요.")
    start = (db["date"].max() - pd.Timedelta(days=cfg.refetch_days + 10)).strftime("%Y-%m-%d")
    new, source, errors = fetcher(start, cfg.sources)
    merged, rep = merge_ohlc(db, new, cfg, now)
    ind = compute_indicators(merged)
    strat = compute_strategy(ind, cfg)
    summary = build_summary(merged, ind, strat, rep, source, errors, now)
    store.write("ohlc", merged)
    store.write("indicators", ind)
    store.write("strategy", strat)
    store.write("summary", summary)
    store.append("log", [now.astimezone(KST).strftime("%Y-%m-%d %H:%M:%S"), source, rep["added"], rep["revised"],
                         str(merged["date"].max().date()), " | ".join(rep["warnings"] + errors)],
                 ["run_at_kst", "source", "added", "revised", "last_date", "warnings"])
    return dict(source=source, errors=errors, report=rep, last_date=str(merged["date"].max().date()),
                rows=len(merged), summary=summary, indicators=ind, strategy=strat, ohlc=merged)


def mirror_to_sheets(res: dict, sheet_id: str, gc=None):
    """(선택) 계산 결과를 Google 스프레드시트에도 그대로 복사한다. 원본 저장소는 바꾸지 않는다."""
    sh = SheetsStore(sheet_id, gc)
    for name in ["ohlc", "indicators", "strategy", "summary"]:
        sh.write(name, res[name])
    rep = res["report"]
    sh.append("log", [datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"), res["source"], rep["added"], rep["revised"],
                      res["last_date"], " | ".join(rep["warnings"] + res["errors"])],
              ["run_at_kst", "source", "added", "revised", "last_date", "warnings"])


# ---------------------------------------------------------------- 조회(시각화)
def plot_quadrant(ind: pd.DataFrame, perspective: str = "l", last_n: int = 260, weekly: bool | None = None, ax=None):
    """관점(s/m/l)의 최근 last_n 거래일 궤적을 4분면에 그린다."""
    import matplotlib.pyplot as plt
    p = next(x for x in PERSPECTIVES if x["key"] == perspective)
    d = ind.dropna(subset=[f"{perspective}_z_trend"]).set_index("date").iloc[-last_n:]
    if weekly is None:
        weekly = last_n > 70
    if weekly:
        d = d.groupby(d.index.to_period("W-FRI")).tail(1)  # 주마다 실제 마지막 거래일
    x, y = d[f"{perspective}_z_trend"], d[f"{perspective}_z_vol"]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    lim = max(3, float(np.ceil(max(x.abs().max(), y.abs().max()) * 1.1)))
    ax.axhline(0, color="#9aa3ab", lw=1); ax.axvline(0, color="#9aa3ab", lw=1)
    ax.fill_between([0, lim], 0, -lim, color="#eef4fb"); ax.fill_between([0, lim], 0, lim, color="#fbf3ea")
    ax.fill_between([-lim, 0], 0, lim, color="#fbeceb"); ax.fill_between([-lim, 0], 0, -lim, color="#f1f2f3")
    n = len(d)
    for i in range(1, n):
        a = 0.15 + 0.85 * i / max(1, n - 1)
        ax.plot(x.iloc[i - 1:i + 1], y.iloc[i - 1:i + 1], color="#1d2226", alpha=a, lw=1.6)
    ax.scatter([x.iloc[-1]], [y.iloc[-1]], s=80, color="#e8251a", zorder=5)
    ax.annotate(str(d.index[-1].date()), (x.iloc[-1], y.iloc[-1]), textcoords="offset points", xytext=(8, 8))
    for (tx, ty, t, ha) in [(lim * .95, -lim * .92, "Up / Low vol", "right"), (lim * .95, lim * .88, "Up / High vol", "right"),
                            (-lim * .95, lim * .88, "Down / High vol", "left"), (-lim * .95, -lim * .92, "Down / Low vol", "left")]:
        ax.text(tx, ty, t, ha=ha, fontsize=10, color="#555c63")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel(f"Trend z ({p['ma']}d disparity)"); ax.set_ylabel(f"Volatility z (ATR{p['atr']}%)")
    ax.set_title(f"KOSPI regime - {p['key'].upper()} ({'weekly' if weekly else 'daily'}, last {last_n} trading days)")
    return ax


# ---------------------------------------------------------------- GitHub Actions 진입점
if __name__ == "__main__":
    # GitHub Actions 기본: 저장소 안의 data/ 폴더가 원본(BACKEND=files)
    cfg = Config(backend=os.environ.get("BACKEND", "files"), sheet_id=os.environ.get("SHEET_ID", ""),
                 data_dir=os.environ.get("DATA_DIR", "data"))
    res = run_update(cfg)
    # 서비스 계정 키(GCP_SA_JSON)와 SHEET_ID가 등록돼 있으면 스프레드시트에도 복사
    if cfg.backend == "files" and os.environ.get("GCP_SA_JSON") and os.environ.get("SHEET_ID"):
        try:
            mirror_to_sheets(res, os.environ["SHEET_ID"])
            print("[mirror] Google 스프레드시트 갱신 완료")
        except Exception as e:  # 시트 복사가 실패해도 웹 페이지 갱신은 계속
            print("[mirror] 스프레드시트 갱신 실패:", type(e).__name__, e)
    print(json.dumps({k: res[k] for k in ["source", "errors", "report", "last_date", "rows"]}, ensure_ascii=False, default=str))
    print(res["summary"].to_string(index=False))
