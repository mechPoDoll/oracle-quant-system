"""동적 유니버스 + 동적 종목수 백테스트.

- 유니버스: 사람이 안 고름. KOSDAQ 시총 상위 N개를 규칙으로 자동 선정.
- 종목 수: 고정 아님. 매일 Parabolic 신호가 켜진 종목을 '있는 만큼' 담고 동적 분배.
- 익절 상한 없음(트레일링 스탑).

사용법:
    python -m examples.run_dynamic
    python -m examples.run_dynamic 40      # 시총 상위 40종목
"""
from __future__ import annotations

import sys

import pandas as pd

from quant import Parabolic, PortfolioBacktester, PortfolioConfig, universe
from quant.data import loader

MONTH = 21
FALLBACK = ["005930", "000660", "035420", "035720", "051910",
            "006400", "247540", "042660", "042700", "086520"]


def rolling_month_returns(equity, window=MONTH):
    e = equity.values
    if len(e) <= window:
        return pd.Series(dtype=float)
    return pd.Series(e[window:] / e[:-window] - 1.0, index=equity.index[window:])


def main(argv):
    n = int(argv[0]) if argv else 25
    codes, dynamic = universe.get_universe_or_fallback(market="KOSDAQ", n=n, fallback=FALLBACK)
    print(f"유니버스: {'KOSDAQ 시총상위 자동선정' if dynamic else 'fallback(하드코딩)'} "
          f"{len(codes)}종목")
    print("  " + " ".join(codes))

    data = {}
    for s in codes:
        try:
            d = loader.load(s, start="2021-01-01")
            if len(d) > 200:
                data[s] = d
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {s}: {e}")
    print(f"  로드 완료: {len(data)}종목")
    print("=" * 58)

    strat = Parabolic(mom=5, ema_fast=10, vol_mult=1.5, atr_k=3.0)
    scores = pd.DataFrame({s: strat.score(data[s]) for s in data})

    # 종목수 고정 안 함: max_positions는 실용상 상한(자금이 너무 잘게 쪼개지는 것 방지)
    cfg = PortfolioConfig(
        initial_cash=100_000, max_positions=8, invest_frac=1.0,
        stop_loss=None, take_profit=None,
    )
    res = PortfolioBacktester(cfg).run(data, strat, scores)

    print("\n[Parabolic · 동적 유니버스 · 동적 종목수]")
    print(res.summary())
    print(f"  최종자산    : {res.equity.iloc[-1]:,.0f}원 (시작 {cfg.initial_cash:,.0f}원)")

    r = rolling_month_returns(res.equity)
    if not r.empty:
        print(f"\n  1달 구간 {len(r)}개")
        print(f"  1달 최고    : {r.max():+.1%}   상위5%: {r.quantile(0.95):+.1%}")
        print(f"  1달 평균    : {r.mean():+.1%}   최악: {r.min():+.1%}")
        print(f"  월 +30%↑ {int((r>=0.3).sum())} | +50%↑ {int((r>=0.5).sum())} | "
              f"+100%↑ {int((r>=1.0).sum())} | +1000%↑ {int((r>=10.0).sum())}")

    if dynamic:
        print("\n[주의] 이 유니버스도 '오늘 상장된' KOSDAQ 목록이라 상장폐지 종목은 빠져 있음")
        print("  (생존편향 완전 제거는 유료 point-in-time 데이터 필요). 단, 내가 급등주를")
        print("  미리 찍어서 고르는 편향은 사라졌다.")


if __name__ == "__main__":
    main(sys.argv[1:])
