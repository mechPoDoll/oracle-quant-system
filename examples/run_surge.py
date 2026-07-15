"""급등 포착(SurgeCatcher) 전략 종합 리포트.

1) 유니버스에 하루 +12% 급등일이 얼마나 있었나 (포착 대상)
2) 급등 직전 봉의 특징 (선행 신호가 존재하는가)
3) SurgeCatcher 진입 신호의 실제 포착률
4) 전략 백테스트(익절 +12% / 손절 -5%)와 1달 수익률 분포

사용법:
    python -m examples.run_surge
    python -m examples.run_surge 005930 000660 ...
"""
from __future__ import annotations

import sys

import pandas as pd

from quant import PortfolioBacktester, PortfolioConfig, SurgeCatcher, scanner, screener
from quant.data import loader

MONTH = 21
DEFAULT_UNIVERSE = [
    "005930", "000660", "035420", "035720", "051910",
    "006400", "247540", "042660", "042700", "086520",
]
TARGET = 0.12


def rolling_month_returns(equity, window=MONTH):
    e = equity.values
    if len(e) <= window:
        return pd.Series(dtype=float)
    return pd.Series(e[window:] / e[:-window] - 1.0, index=equity.index[window:])


def main(argv):
    universe = argv if argv else DEFAULT_UNIVERSE
    data = {s: loader.load(s, start="2021-01-01") for s in universe}
    print(f"\n유니버스 {len(data)}종목 | 목표: 하루 +{int(TARGET*100)}% 포착")
    print("=" * 60)

    # 1) 급등일 스캔
    surges = scanner.find_surge_days(data, threshold=TARGET)
    total_surge = surges[f"close_+{int(TARGET*100)}%_days"].sum()
    total_bars = surges["bars"].sum()
    print(f"\n[1] 하루 +{int(TARGET*100)}% 급등일: 전체 {total_bars}봉 중 {total_surge}일 "
          f"({total_surge/total_bars:.2%})")
    print("    종목별 급등일 수:")
    for _, r in surges.sort_values(f"close_+{int(TARGET*100)}%_days", ascending=False).iterrows():
        print(f"      {r['symbol']}: {r[f'close_+{int(TARGET*100)}%_days']}일")

    # 2) 선행 신호 존재 여부
    print("\n[2] 급등 직전 봉의 특징:")
    for k, v in scanner.surge_precursors(data, threshold=TARGET).items():
        print(f"      {k}: {v}")

    # 3) SurgeCatcher 포착률
    strat = SurgeCatcher(vol_mult=3.0, breakout=20, min_gain=0.05, close_strength=0.6, max_hold=2)
    print("\n[3] SurgeCatcher 진입 신호 포착률:")
    for k, v in scanner.capture_stats(data, strat, target=TARGET).items():
        print(f"      {k}: {v}")

    # 4) 백테스트: 익절 +12% / 손절 -5%
    scores, _ = screener.score_universe(data, min_turnover=1e8)
    cfg = PortfolioConfig(
        initial_cash=100_000, max_positions=3, invest_frac=1.0,
        stop_loss=0.05, take_profit=TARGET,
    )
    res = PortfolioBacktester(cfg).run(data, strat, scores)
    print("\n[4] SurgeCatcher 포트폴리오 백테스트 (익절 +12%/손절 -5%):")
    print(res.summary())
    print(f"      최종자산: {res.equity.iloc[-1]:,.0f}원 (시작 {cfg.initial_cash:,.0f}원)")

    r = rolling_month_returns(res.equity)
    if not r.empty:
        print(f"\n    1달 구간 {len(r)}개: 평균 {r.mean():+.1%} | 최고 {r.max():+.1%} | 최악 {r.min():+.1%}")
        print(f"    월 +30%↑: {(r>=0.3).sum()}개 | 월 +100%↑: {(r>=1.0).sum()}개 | "
              f"월 +1000%↑: {(r>=10.0).sum()}개")


if __name__ == "__main__":
    main(sys.argv[1:])
