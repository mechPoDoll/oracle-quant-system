"""동적 유니버스 빌더.

사람이 종목을 손으로 고르지 않고, KRX 상장목록에서 규칙으로 후보를 뽑는다.
FinanceDataReader의 StockListing 사용.

주의(정직):
  - StockListing은 '오늘 시점' 상장목록이라 상장폐지된 종목이 빠져 있다(생존편향은
    완전히 없앨 수 없음). 다만 '내가 특정 급등주를 미리 아는' 편향은 제거된다.
  - 시가총액/이름 기준 필터라 point-in-time이 아니다. 진짜 검증엔 유료 데이터 필요.
"""
from __future__ import annotations

import re

import pandas as pd

_EXCLUDE = re.compile(r"(?:스팩|우$|우B$|[0-9]+우|리츠|ETF|ETN|인버스|레버리지)")


def get_dynamic_universe(market: str = "KOSDAQ", n: int = 30,
                         min_marcap: float = 3e11) -> list[str]:
    """시총 상위 n개 보통주 코드 반환. 실패 시 예외."""
    import FinanceDataReader as fdr  # type: ignore

    lst = fdr.StockListing(market)
    lst = lst.rename(columns={c: c.lower() for c in lst.columns})
    code_col = next((c for c in ("code", "symbol") if c in lst.columns), None)
    name_col = next((c for c in ("name",) if c in lst.columns), None)
    cap_col = next((c for c in ("marcap", "market cap", "marketcap") if c in lst.columns), None)
    if code_col is None:
        raise ValueError(f"상장목록에 코드 컬럼 없음: {list(lst.columns)}")

    df = lst.copy()
    if name_col:
        df = df[~df[name_col].astype(str).str.contains(_EXCLUDE, na=False)]
    df = df[df[code_col].astype(str).str.match(r"^\d{6}$")]
    if cap_col and cap_col in df.columns:
        df = df[df[cap_col].fillna(0) >= min_marcap]
        df = df.sort_values(cap_col, ascending=False)

    return df[code_col].astype(str).head(n).tolist()


def get_universe_or_fallback(market: str = "KOSDAQ", n: int = 30,
                             fallback: list[str] | None = None) -> tuple[list[str], bool]:
    """(코드리스트, 동적성공여부). 실패하면 fallback 반환."""
    try:
        codes = get_dynamic_universe(market=market, n=n)
        if codes:
            return codes, True
    except Exception as e:  # noqa: BLE001
        print(f"[universe] 동적 구성 실패({e}) → fallback 사용")
    return (fallback or []), False
