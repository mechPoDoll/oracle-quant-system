"""멀티종목 포트폴리오 백테스터.

매 봉:
  1) 보유 종목의 장중 손절/익절 판정(저가/고가)
  2) 스크리너 점수 상위 N + 콤보 신호 ON = 목표 보유집합
  3) 목표에서 빠진 종목 청산, 새로 든 종목 매수(슬롯 균등 배분)
신호·점수는 전 봉 종가 기준(1봉 지연)으로 당일 시가에 체결 → 룩어헤드 방지.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import metrics as _metrics
from .engine import BacktestConfig


@dataclass
class PortfolioConfig(BacktestConfig):
    max_positions: int = 5       # 동시 보유 종목 수
    invest_frac: float = 1.0     # 자산 중 투자 비율(1.0 = 풀투자)


@dataclass
class PortfolioResult:
    equity: pd.Series
    trades: pd.DataFrame
    metrics: _metrics.Metrics
    config: PortfolioConfig = field(repr=False)

    def summary(self) -> str:
        return "\n".join(f"  {k:<10}: {v}" for k, v in self.metrics.as_dict().items())


class PortfolioBacktester:
    def __init__(self, config: PortfolioConfig | None = None):
        self.cfg = config or PortfolioConfig()

    def run(self, data: dict[str, pd.DataFrame], combo, scores: pd.DataFrame) -> PortfolioResult:
        cfg = self.cfg
        idx = scores.index
        symbols = list(data.keys())

        # 종목별 패널 정렬
        op = pd.DataFrame({s: data[s]["open"] for s in symbols}).reindex(idx)
        hi = pd.DataFrame({s: data[s]["high"] for s in symbols}).reindex(idx)
        lo = pd.DataFrame({s: data[s]["low"] for s in symbols}).reindex(idx)
        cl = pd.DataFrame({s: data[s]["close"] for s in symbols}).reindex(idx)

        # 콤보 신호(0/1) 패널, 1봉 지연
        sig = pd.DataFrame({s: combo.generate_signals(data[s]) for s in symbols}).reindex(idx)
        sig = sig.shift(1).fillna(0)
        sc = scores.shift(1)

        cash = cfg.initial_cash
        pos: dict[str, dict] = {}   # symbol -> {shares, entry}
        equity = np.empty(len(idx))
        trades: list[dict] = []

        def portfolio_value(i):
            v = cash
            for s, p in pos.items():
                v += p["shares"] * cl.iat[i, cl.columns.get_loc(s)]
            return v

        def sell(s, price, when, reason):
            nonlocal cash
            p = pos.pop(s)
            fill = price * (1 - cfg.slippage)
            proceeds = p["shares"] * fill * (1 - cfg.commission - cfg.sell_tax)
            gross_in = p["shares"] * p["entry"] * (1 + cfg.commission)
            trades.append({"symbol": s, "exit_time": when, "return_pct": proceeds / gross_in - 1,
                           "reason": reason})
            cash += proceeds

        def buy(s, price, alloc):
            nonlocal cash
            if not (price > 0) or not np.isfinite(price):  # 0/NaN 시가 방어
                return
            fill = price * (1 + cfg.slippage)
            budget = min(alloc, cash)
            qty = budget / (fill * (1 + cfg.commission))
            if not cfg.allow_fractional:
                qty = float(int(qty))
            if qty <= 0:
                return
            cash -= qty * fill * (1 + cfg.commission)
            pos[s] = {"shares": qty, "entry": fill}

        for i in range(len(idx)):
            when = idx[i]

            # 1) 손절/익절
            for s in list(pos.keys()):
                entry = pos[s]["entry"]
                l = lo.iat[i, lo.columns.get_loc(s)]
                h = hi.iat[i, hi.columns.get_loc(s)]
                stop_px = entry * (1 - cfg.stop_loss) if cfg.stop_loss else None
                tp_px = entry * (1 + cfg.take_profit) if cfg.take_profit else None
                if stop_px is not None and l <= stop_px:
                    sell(s, stop_px, when, "stop")
                elif tp_px is not None and h >= tp_px:
                    sell(s, tp_px, when, "take_profit")

            # 2) 목표 보유집합: 신호 ON 종목 '전부'(점수 순). max_positions는 실용상 상한일 뿐.
            row = sc.iloc[i].where(sig.iloc[i] == 1).dropna().sort_values(ascending=False)
            desired = list(row.head(cfg.max_positions).index)
            n_target = len(desired)  # 오늘 살 만한 종목 수 = 유동적

            # 3) 이탈 종목 청산(시가)
            for s in list(pos.keys()):
                if s not in desired:
                    sell(s, op.iat[i, op.columns.get_loc(s)], when, "rotate")

            # 4) 신규 편입: '현재 목표 종목 수'로 동적 균등 배분 (개수 고정 아님)
            new = [s for s in desired if s not in pos]
            if new and n_target > 0:
                alloc = portfolio_value(i) * cfg.invest_frac / n_target
                for s in new:
                    o = op.iat[i, op.columns.get_loc(s)]
                    if o == o:  # not NaN
                        buy(s, o, alloc)

            equity[i] = portfolio_value(i)

        # 종료 청산
        for s in list(pos.keys()):
            sell(s, cl.iat[len(idx) - 1, cl.columns.get_loc(s)], idx[-1], "final")
        equity[-1] = cash

        equity_s = pd.Series(equity, index=idx, name="equity").dropna()
        trades_df = pd.DataFrame(trades)
        m = _metrics.compute(equity_s, trades_df)
        return PortfolioResult(equity_s, trades_df, m, cfg)
