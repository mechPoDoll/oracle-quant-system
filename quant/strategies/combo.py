"""콤보(앙상블) 전략: 4개 하위 전략을 가중 합산해 하나의 신호로 만든다.

- score(df): 0~1 확신도. 각 하위전략 신호(0/1)의 가중 평균 + 추세 필터.
- generate_signals(df): score가 진입 임계값 이상이면 1, 청산 임계값 이하로 떨어지면 0(히스테리시스).

가중치를 바꾸면 성격이 달라진다. 기본값은 '추세+돌파+거래량'에 무게를 실은 공격형.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import ema
from .base import Strategy
from .ma_trend import MaTrend
from .breakout import Breakout
from .rsi_reversal import RsiReversal
from .volume_momentum import VolumeMomentum


class Combo(Strategy):
    name = "combo"

    DEFAULT_WEIGHTS = {
        "ma_trend": 0.30,
        "breakout": 0.30,
        "volume_momentum": 0.30,
        "rsi_reversal": 0.10,
    }

    def __init__(self, weights: dict | None = None,
                 entry_threshold: float = 0.5, exit_threshold: float = 0.25,
                 trend_filter: int = 60):
        weights = weights or dict(self.DEFAULT_WEIGHTS)
        super().__init__(weights=weights, entry_threshold=entry_threshold,
                         exit_threshold=exit_threshold, trend_filter=trend_filter)
        self._subs = {
            "ma_trend": MaTrend(),
            "breakout": Breakout(),
            "volume_momentum": VolumeMomentum(),
            "rsi_reversal": RsiReversal(),
        }

    def score(self, df: pd.DataFrame) -> pd.Series:
        total = sum(self.weights.values())
        s = pd.Series(0.0, index=df.index)
        for name, strat in self._subs.items():
            w = self.weights.get(name, 0.0)
            if w:
                s = s + w * strat.generate_signals(df).astype(float)
        s = s / total

        # 추세 필터: 장기 EMA 아래면 확신도를 깎는다(하락장 진입 억제)
        if self.trend_filter:
            trend_ok = (df["close"] > ema(df["close"], self.trend_filter)).astype(float)
            s = s * (0.4 + 0.6 * trend_ok)  # 추세 어긋나면 최대 40%로 감쇄
        return s.fillna(0.0)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        s = self.score(df).values
        out = np.zeros(len(df), dtype=int)
        pos = 0
        for i in range(len(df)):
            if pos == 0 and s[i] >= self.entry_threshold:
                pos = 1
            elif pos == 1 and s[i] <= self.exit_threshold:
                pos = 0
            out[i] = pos
        return pd.Series(out, index=df.index)
