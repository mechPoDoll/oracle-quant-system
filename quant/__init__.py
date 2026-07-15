"""quant: 하이리스크 스윙/단타 전략 백테스트 & 자동매매 프레임워크."""
from .backtest.engine import Backtester, BacktestConfig, BacktestResult
from .backtest.portfolio import PortfolioBacktester, PortfolioConfig, PortfolioResult
from .strategies.ma_trend import MaTrend
from .strategies.breakout import Breakout
from .strategies.rsi_reversal import RsiReversal
from .strategies.volume_momentum import VolumeMomentum
from .strategies.combo import Combo
from .strategies.surge import SurgeCatcher
from .strategies.parabolic import Parabolic
from . import screener, scanner

STRATEGIES = {
    "ma_trend": MaTrend,
    "breakout": Breakout,
    "rsi_reversal": RsiReversal,
    "volume_momentum": VolumeMomentum,
    "combo": Combo,
    "surge": SurgeCatcher,
    "parabolic": Parabolic,
}

__all__ = [
    "Backtester", "BacktestConfig", "BacktestResult",
    "PortfolioBacktester", "PortfolioConfig", "PortfolioResult",
    "MaTrend", "Breakout", "RsiReversal", "VolumeMomentum", "Combo", "SurgeCatcher",
    "Parabolic", "screener", "scanner", "STRATEGIES",
]
