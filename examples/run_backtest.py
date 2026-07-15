"""4개 전략 백테스트 실행 예제.

사용법:
    python -m examples.run_backtest                # 기본 종목/전략 전체
    python -m examples.run_backtest 005930 ma_trend
    python -m examples.run_backtest 005930         # 해당 종목 전체 전략

종목코드 예: 005930(삼성전자), 000660(SK하이닉스), 042660(한화오션)
FinanceDataReader 미설치 시 자동으로 합성 데이터로 동작한다.
"""
from __future__ import annotations

import sys

from quant import STRATEGIES, Backtester, BacktestConfig
from quant.data import loader


def main(argv: list[str]) -> None:
    symbol = argv[0] if len(argv) > 0 else "005930"
    picks = [argv[1]] if len(argv) > 1 else list(STRATEGIES.keys())

    df = loader.load(symbol, start="2021-01-01")
    print(f"\n종목 {symbol} | 기간 {df.index[0].date()} ~ {df.index[-1].date()} "
          f"| {len(df)}봉\n" + "=" * 52)

    # 하이리스크 세팅: 풀매수 + 손절 -6% / 익절 +12%
    cfg = BacktestConfig(
        initial_cash=100_000,
        position_size=1.0,
        stop_loss=0.06,
        take_profit=0.12,
    )
    bt = Backtester(cfg)

    for name in picks:
        strat = STRATEGIES[name]()
        signals = strat.generate_signals(df)
        res = bt.run(df, signals)
        print(f"\n[{name}] {strat}")
        print(res.summary())
        print(f"  최종자산    : {res.equity.iloc[-1]:,.0f}원 "
              f"(시작 {cfg.initial_cash:,.0f}원)")


if __name__ == "__main__":
    main(sys.argv[1:])
