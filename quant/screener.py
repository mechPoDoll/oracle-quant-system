"""종목 선정 스크리너.

여러 종목의 OHLCV를 받아, 각 날짜마다 '오늘 사기 좋은 종목' 점수를 매긴다.
점수 = 모멘텀 + 거래량급증 + 추세 + 변동성(고위험 가점)의 교차단면 z-score 합.
유동성(거래대금)이 최소 기준 미만인 종목은 후보에서 제외한다.

반환:
    scores: DataFrame (index=날짜, columns=종목) — 높을수록 매수 우선
    eligible: DataFrame (bool) — 유동성 통과 여부
모든 값은 '그 날 종가까지의 정보'로 계산된다. 백테스터가 다음 봉에 체결한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import atr, ema, volume_ratio


def _zscore(df: pd.DataFrame) -> pd.DataFrame:
    """행(날짜)별 교차단면 z-score."""
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0)


def build_features(data: dict[str, pd.DataFrame], *,
                   mom_period: int = 20, vol_period: int = 20,
                   trend_period: int = 50, atr_period: int = 14):
    """종목별 시계열 → 팩터별 교차단면 패널."""
    close = pd.DataFrame({s: d["close"] for s, d in data.items()})
    volume = pd.DataFrame({s: d["volume"] for s, d in data.items()})

    momentum = close.pct_change(mom_period)
    volsurge = pd.DataFrame({s: volume_ratio(data[s]["volume"], vol_period)
                             for s in data})
    trend = pd.DataFrame({s: (data[s]["close"] / ema(data[s]["close"], trend_period) - 1)
                          for s in data})
    vola = pd.DataFrame({s: atr(data[s], atr_period) / data[s]["close"] for s in data})
    turnover = (close * volume)  # 거래대금(원)

    return {
        "close": close, "momentum": momentum, "volsurge": volsurge,
        "trend": trend, "vola": vola, "turnover": turnover,
    }


def score_universe(data: dict[str, pd.DataFrame], *,
                   weights: dict | None = None,
                   min_turnover: float = 1e8,   # 최소 일평균 거래대금 1억원
                   turnover_window: int = 20):
    """교차단면 종목 점수 + 유동성 통과 여부 반환."""
    weights = weights or {
        "momentum": 1.0,   # 최근 상승 강도
        "volsurge": 0.8,   # 거래량 급증 = 관심 유입
        "trend": 0.7,      # 중기 추세 정배열
        "vola": 0.5,       # 변동성 = 고위험 고수익 가점(공격형)
    }
    f = build_features(data)

    score = (
        weights["momentum"] * _zscore(f["momentum"]) +
        weights["volsurge"] * _zscore(f["volsurge"]) +
        weights["trend"] * _zscore(f["trend"]) +
        weights["vola"] * _zscore(f["vola"])
    )

    avg_turnover = f["turnover"].rolling(turnover_window, min_periods=5).mean()
    eligible = avg_turnover >= min_turnover

    score = score.where(eligible)  # 유동성 미달은 NaN → 후보 제외
    return score, eligible


def top_n(scores: pd.Series, n: int) -> list[str]:
    """특정 날짜의 점수 Series에서 상위 n개 종목코드."""
    return list(scores.dropna().sort_values(ascending=False).head(n).index)
