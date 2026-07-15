"""Parabolic: '1달 안 최고 수익'을 노리는 급가속 추종 전략.

설계 철학(기존 전략과 정반대):
  - 고정 익절 없음 → 포물선 상승을 끝까지 태운다(최고의 달을 만드는 핵심).
  - 대신 샹들리에(chandelier) 트레일링 스탑: 진입 후 고점 - k*ATR 밑으로 밀리면 청산.
  - 가속도 진입: 단기 상승률이 '증가'(2차 미분 +)하는 국면 = 상승 초입만.

진입(당일 종가 확정 → 다음날 시가 체결):
  1) 가속: roc(mom) > 0 그리고 roc가 직전보다 커짐(accel > 0)
  2) 추세: 종가 > 단기 EMA
  3) 관심: 거래량비율 >= vol_mult
청산: 종가가 (보유 중 최고가 - k*ATR) 아래 또는 단기 EMA 아래.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import atr, ema, volume_ratio
from .base import Strategy


class Parabolic(Strategy):
    name = "parabolic"

    def __init__(self, mom: int = 5, ema_fast: int = 10, vol_period: int = 20,
                 vol_mult: float = 1.5, atr_period: int = 14, atr_k: float = 3.0):
        super().__init__(mom=mom, ema_fast=ema_fast, vol_period=vol_period,
                         vol_mult=vol_mult, atr_period=atr_period, atr_k=atr_k)

    def score(self, df: pd.DataFrame) -> pd.Series:
        """스크리너용 확신도: 가속 강도(0~1로 클리핑)."""
        roc = df["close"].pct_change(self.mom)
        accel = roc - roc.shift(self.mom)
        s = (accel * 10).clip(0, 1)  # 가속 클수록 높음
        return s.fillna(0.0)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"].values
        high = df["high"].values
        ema_f = ema(df["close"], self.ema_fast).values
        atr_v = atr(df, self.atr_period).values
        roc = df["close"].pct_change(self.mom)
        accel = (roc - roc.shift(self.mom)).values
        roc_v = roc.values
        volr = volume_ratio(df["volume"], self.vol_period).values

        out = np.zeros(len(df), dtype=int)
        pos = 0
        peak = 0.0
        for i in range(len(df)):
            entry = (
                accel[i] == accel[i] and accel[i] > 0 and
                roc_v[i] > 0 and
                close[i] > ema_f[i] and
                volr[i] >= self.vol_mult
            )
            if pos == 0:
                if entry:
                    pos = 1
                    peak = high[i]
            else:
                peak = max(peak, high[i])
                trail = peak - self.atr_k * atr_v[i]
                if close[i] < trail or close[i] < ema_f[i]:
                    pos = 0
            out[i] = pos
        return pd.Series(out, index=df.index)
