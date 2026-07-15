"""급등일 스캐너 & 포착률 분석.

- find_surge_days: 하루 +threshold% 이상 오른 날이 얼마나 있었는지 종목별 집계.
- surge_precursors: 급등일 '직전 날'의 특징(거래량비율, 전일 수익률 등) 평균.
- capture_stats: 어떤 진입 신호가 '다음날 장중 +target%'를 실제로 얼마나 잡아냈는지.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import volume_ratio


def find_surge_days(data: dict[str, pd.DataFrame], threshold: float = 0.12) -> pd.DataFrame:
    rows = []
    for s, d in data.items():
        chg = d["close"].pct_change()
        intraday = d["high"] / d["close"].shift(1) - 1  # 전일종가 대비 장중 고가
        rows.append({
            "symbol": s,
            "bars": len(d),
            f"close_+{int(threshold*100)}%_days": int((chg >= threshold).sum()),
            f"intraday_+{int(threshold*100)}%_days": int((intraday >= threshold).sum()),
            "surge_rate": float((chg >= threshold).mean()),
        })
    return pd.DataFrame(rows)


def surge_precursors(data: dict[str, pd.DataFrame], threshold: float = 0.12) -> dict:
    """급등일 직전 봉의 특징 평균 vs 전체 평균."""
    prev_volr, prev_ret, all_volr = [], [], []
    for s, d in data.items():
        chg = d["close"].pct_change()
        vr = volume_ratio(d["volume"], 20)
        ret1 = d["close"].pct_change()
        surge_idx = np.where((chg >= threshold).values)[0]
        for i in surge_idx:
            if i - 1 >= 0:
                prev_volr.append(vr.iloc[i - 1])
                prev_ret.append(ret1.iloc[i - 1])
        all_volr.append(vr)
    prev_volr = pd.Series(prev_volr).dropna()
    prev_ret = pd.Series(prev_ret).dropna()
    base_volr = pd.concat(all_volr).dropna()
    return {
        "급등 직전 거래량비율(평균)": round(float(prev_volr.mean()), 2),
        "전체 거래량비율(평균)": round(float(base_volr.mean()), 2),
        "급등 직전 전일수익률(평균)": f"{prev_ret.mean():+.2%}",
        "표본(급등일 수)": len(prev_ret),
    }


def capture_stats(data: dict[str, pd.DataFrame], strat, target: float = 0.12) -> dict:
    """진입 신호(당일 종가 확정) → 다음날 시가 진입 → 장중 고가가 +target 도달했는가."""
    n_signals = 0
    n_capture = 0
    n_up = 0
    for s, d in data.items():
        sig = strat.generate_signals(d)
        # 신호가 0→1로 바뀌는 '신규 진입' 지점만
        entry = (sig.diff() == 1)
        idx = np.where(entry.values)[0]
        o = d["open"].values
        h = d["high"].values
        c = d["close"].values
        for i in idx:
            j = i + 1  # 다음 봉 진입
            if j >= len(d):
                continue
            n_signals += 1
            if h[j] >= o[j] * (1 + target):
                n_capture += 1
            if c[j] >= o[j]:
                n_up += 1
    return {
        "진입 신호 수": n_signals,
        f"다음날 +{int(target*100)}% 도달(포착)": n_capture,
        "포착률": f"{(n_capture / n_signals):.1%}" if n_signals else "N/A",
        "다음날 양봉 비율": f"{(n_up / n_signals):.1%}" if n_signals else "N/A",
    }
