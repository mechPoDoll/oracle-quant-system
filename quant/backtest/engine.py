"""단일 종목 이벤트 기반 백테스트 엔진.

핵심 원칙
- 신호는 봉 종가에 확정, 체결은 '다음 봉 시가'에서 발생 → 룩어헤드 방지
- 손절/익절은 봉 내 저가/고가로 장중 체결 판정 (보수적: 손절 우선 체크)
- 비용: 매매 수수료(양방향) + 매도세(sell) + 슬리피지 반영
- 포지션 사이징: 진입 시 자산의 position_size 비율만큼 매수 (레버리지 흉내는 >1.0)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import metrics as _metrics


@dataclass
class BacktestConfig:
    initial_cash: float = 100_000.0     # 10만원
    commission: float = 0.00015          # 편도 수수료 0.015%
    sell_tax: float = 0.0015             # 매도세 0.15%
    slippage: float = 0.001              # 편도 슬리피지 0.1%
    position_size: float = 1.0           # 자산 대비 진입 비율 (1.0 = 풀매수)
    stop_loss: float | None = 0.05       # 손절 -5% (None이면 미사용)
    take_profit: float | None = 0.10     # 익절 +10% (None이면 미사용)
    allow_fractional: bool = True        # 소수점 수량 허용(가상). False면 정수 주(株)


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    metrics: _metrics.Metrics
    config: BacktestConfig = field(repr=False)

    def summary(self) -> str:
        lines = [f"  {k:<10}: {v}" for k, v in self.metrics.as_dict().items()]
        return "\n".join(lines)


class Backtester:
    def __init__(self, config: BacktestConfig | None = None):
        self.cfg = config or BacktestConfig()

    def run(self, df: pd.DataFrame, signals: pd.Series) -> BacktestResult:
        cfg = self.cfg
        df = df.copy()
        signals = signals.reindex(df.index).fillna(0).astype(int)
        # 다음 봉에 체결하기 위해 신호를 한 칸 지연
        target = signals.shift(1).fillna(0).astype(int)

        o = df["open"].values
        h = df["high"].values
        l = df["low"].values
        c = df["close"].values
        tgt = target.values
        idx = df.index

        cash = cfg.initial_cash
        shares = 0.0
        entry_price = 0.0
        equity = np.empty(len(df))
        trades: list[dict] = []

        def buy(price, when):
            nonlocal cash, shares, entry_price
            fill = price * (1 + cfg.slippage)
            budget = (cash + shares * price) * cfg.position_size
            budget = min(budget, cash)
            qty = budget / (fill * (1 + cfg.commission))
            if not cfg.allow_fractional:
                qty = float(int(qty))
            if qty <= 0:
                return
            cost = qty * fill * (1 + cfg.commission)
            cash -= cost
            shares = qty
            entry_price = fill

        def sell(price, when, reason):
            nonlocal cash, shares, entry_price
            if shares <= 0:
                return
            fill = price * (1 - cfg.slippage)
            proceeds = shares * fill * (1 - cfg.commission - cfg.sell_tax)
            gross_in = shares * entry_price * (1 + cfg.commission)
            ret_pct = proceeds / gross_in - 1
            cash += proceeds
            trades.append({
                "exit_time": when, "entry_price": entry_price,
                "exit_price": fill, "shares": shares,
                "return_pct": ret_pct, "reason": reason,
            })
            shares = 0.0
            entry_price = 0.0

        for i in range(len(df)):
            # 1) 보유 중이면 장중 손절/익절 먼저 판정 (당일 시가 기준 게이트 아님, 보수적)
            if shares > 0:
                stop_px = entry_price * (1 - cfg.stop_loss) if cfg.stop_loss else None
                tp_px = entry_price * (1 + cfg.take_profit) if cfg.take_profit else None
                # 손절 우선(최악 가정)
                if stop_px is not None and l[i] <= stop_px:
                    sell(stop_px, idx[i], "stop")
                elif tp_px is not None and h[i] >= tp_px:
                    sell(tp_px, idx[i], "take_profit")

            # 2) 목표 포지션에 맞춰 시가 체결
            if shares == 0 and tgt[i] == 1:
                buy(o[i], idx[i])
            elif shares > 0 and tgt[i] == 0:
                sell(o[i], idx[i], "signal")

            equity[i] = cash + shares * c[i]

        # 마지막 봉 강제 청산
        if shares > 0:
            sell(c[-1], idx[-1], "final")
            equity[-1] = cash

        equity_s = pd.Series(equity, index=idx, name="equity")
        trades_df = pd.DataFrame(trades)
        m = _metrics.compute(equity_s, trades_df)
        return BacktestResult(equity_s, trades_df, m, cfg)
