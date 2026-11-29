"""Event-type tags for headlines: fixed keyword rules, written down before any round 3 result.

A headline can carry several tags. The rules are deliberately simple and transparent: they are
case-insensitive regular expressions, so anyone can read exactly what counts as, say, a legal story.
"""

from __future__ import annotations

import re

import pandas as pd

TAG_RULES: dict[str, str] = {
    "earnings": (
        r"\b(earnings|eps|quarterly (results|profit|revenue|earnings)|fiscal (first|second|third|fourth) quarter|"
        r"(beats?|misses?|tops?|lags?) (estimates|expectations|forecasts|consensus)|reports? (q[1-4]|quarter))"
    ),
    "guidance": (
        r"\b(guidance|outlook|(raises?|cuts?|lowers?|boosts?|trims?|reaffirms?|reiterates?) "
        r"(its |full-year |annual |fy )*(forecast|outlook|guidance|target)s?|expects? (revenue|profit|earnings|sales))"
    ),
    "mna": (
        r"\b(acquires?|acquired|acquisition|merger|merges?|takeover|buyout|agrees? to (buy|acquire|sell)|"
        r"to (buy|acquire)|bid for|divest\w*|spin-?off|joint venture)"
    ),
    "analyst": (
        r"\b(upgrades?|downgrades?|price targets?|(raises?|cuts?|lowers?) (its )?(price )?target|initiates? coverage|"
        r"reiterates?|overweight|underweight|outperform|underperform|analysts?)"
    ),
    "legal": (
        r"\b(lawsuits?|sues?|sued|settles?|settlement|probe|investigation|subpoena|antitrust|recall|fraud|"
        r"fined?|penalty|regulators?|sec charges|class action)"
    ),
    "product": (
        r"\b(launch\w*|unveils?|new product|introduces?|rolls? out|rollout|approval|approves?|approved|"
        r"patent|contract (win|award)|wins? contract)"
    ),
    "management": (
        r"\b(ceo|cfo|chief executive|chief financial|resigns?|steps? down|appoints?|names? (a )?(new )?"
        r"(ceo|cfo|chairman|president)|chairman)"
    ),
    "capital": (
        r"\b(dividends?|buybacks?|repurchases?|stock split|share (sale|offering)|public offering|"
        r"debt offering|bond (sale|offering)|raises? \$)"
    ),
}

TAG_NAMES = list(TAG_RULES)
_COMPILED = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in TAG_RULES.items()}


def tag_headlines(headlines: pd.Series) -> pd.DataFrame:
    """Boolean frame with one column per tag, aligned to ``headlines``."""
    text = headlines.fillna("").astype(str)
    return pd.DataFrame({name: text.map(lambda t, rx=rx: rx.search(t) is not None) for name, rx in _COMPILED.items()},
                        index=headlines.index)
