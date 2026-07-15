"""SurgeCatcher: 급등 시작 신호를 포착해 다음날 지속을 노리는 초단기 전략.

진입(당일 종가 확정 → 다음날 시가 체결) 조건 4개 동시 충족:
  1) 거래량 폭발: 20일 평균 대비 vol_mult배 이상
  2) 신고가 돌파: 종가가 직전 breakout일 최고가 위
  3) 강한 상승: 당일 수익률 >= min_gain
  4) 강한 마감: 종가가 당일 (고가-저가) 구간 상단 close_strength 이상

보유: max_hold봉 동안만 유지(초단기). 그 안에 익절/손절은 백테스트 엔진이 처리.
재신호가 뜨면 보유기간이 리셋된다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import rolling_high, volume_ratio
from .base import Strategy


class SurgeCatcher(Strategy):
    name = "surge"

    def __init__(self, vol_period: int = 20, vol_mult: float = 3.0,
                 breakout: int = 20, min_gain: float = 0.05,
                 close_strength: float = 0.6, max_hold: int = 2):
        super().__init__(vol_period=vol_period, vol_mult=vol_mult, breakout=breakout,
                         min_gain=min_gain, close_strength=close_strength, max_hold=max_hold)

    def entry_condition(self, df: pd.DataFrame) -> pd.Series:
        vr = volume_ratio(df["volume"], self.vol_period)
        hh = rolling_high(df["high"], self.breakout)
        day_ret = df["close"].pct_change()
        rng = (df["high"] - df["low"]).replace(0, np.nan)
        close_pos = (df["close"] - df["low"]) / rng  # 0=저가마감, 1=고가마감

        cond = (
            (vr >= self.vol_mult) &
            (df["close"] > hh) &
            (day_ret >= self.min_gain) &
            (close_pos >= self.close_strength)
        )
        return cond.fillna(False)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        entry = self.entry_condition(df).values
        out = np.zeros(len(df), dtype=int)
        hold = 0
        for i in range(len(df)):
            if entry[i]:
                hold = self.max_hold  # 신규/재진입 → 보유기간 리셋
            if hold > 0:
                out[i] = 1
                hold -= 1
        return pd.Series(out, index=df.index)
