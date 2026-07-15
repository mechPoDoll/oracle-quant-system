"""OHLCV 데이터 로더.

우선순위:
1) data/<symbol>.csv 캐시가 있으면 사용
2) FinanceDataReader 설치되어 있으면 KRX에서 다운로드 후 캐시
3) 둘 다 안되면 재현 가능한 합성 데이터 생성(개발/데모용)

반환 DataFrame 규격: index=DatetimeIndex, 컬럼=[open, high, low, close, volume]
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
COLUMNS = ["open", "high", "low", "close", "volume"]


def _cache_path(symbol: str) -> Path:
    return DATA_DIR / f"{symbol}.csv"


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: c.lower() for c in df.columns})
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"필수 컬럼 누락: {missing} / 보유: {list(df.columns)}")
    df = df[COLUMNS].copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # 실데이터 정제: 0/음수 가격(거래정지일 등 FDR 결측)은 NaN 처리 후 앞/뒤 값으로 보정
    price_cols = ["open", "high", "low", "close"]
    df[price_cols] = df[price_cols].where(df[price_cols] > 0)
    df[price_cols] = df[price_cols].ffill().bfill()
    df["volume"] = df["volume"].fillna(0)
    return df.dropna()


def load(symbol: str, start: str = "2020-01-01", end: str | None = None,
         use_cache: bool = True) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = _cache_path(symbol)

    if use_cache and cache.exists():
        df = pd.read_csv(cache, index_col=0)
        return _normalize(df).loc[start:end]

    df = _try_fdr(symbol, start, end)
    if df is None:
        print(f"[loader] FinanceDataReader 없음/실패 → '{symbol}' 합성 데이터 생성")
        df = _synthetic(symbol, start, end)

    df = _normalize(df)
    df.to_csv(cache)
    return df.loc[start:end]


def _try_fdr(symbol: str, start: str, end: str | None):
    try:
        import FinanceDataReader as fdr  # type: ignore
    except ImportError:
        return None
    try:
        df = fdr.DataReader(symbol, start, end)
        if df is None or df.empty:
            return None
        return df
    except Exception as e:  # noqa: BLE001
        print(f"[loader] FDR 다운로드 실패({symbol}): {e}")
        return None


def _synthetic(symbol: str, start: str, end: str | None, s0: float = 50000.0) -> pd.DataFrame:
    """기하 브라운 운동 + 변동성 군집으로 그럴싸한 일봉 생성. symbol로 시드 고정."""
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    idx = pd.bdate_range(start, end)
    n = len(idx)
    rng = np.random.default_rng(abs(hash(symbol)) % (2**32))

    # 변동성 군집(간단한 GARCH 느낌)
    vol = np.empty(n)
    vol[0] = 0.02
    shocks = rng.standard_normal(n)
    for i in range(1, n):
        vol[i] = np.sqrt(0.00002 + 0.9 * vol[i - 1] ** 2 + 0.05 * (shocks[i - 1] * vol[i - 1]) ** 2)

    drift = 0.0003
    rets = drift + vol * shocks
    close = s0 * np.exp(np.cumsum(rets))

    intraday = vol * rng.uniform(0.3, 1.2, n)
    open_ = close * (1 + rng.normal(0, 1, n) * intraday * 0.3)
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 1, n)) * intraday)
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 1, n)) * intraday)
    volume = rng.integers(100_000, 5_000_000, n) * (1 + 3 * np.abs(rets) / vol)

    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close,
        "volume": volume.astype(int),
    }, index=idx)
