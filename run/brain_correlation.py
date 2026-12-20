"""Local comparison of portfolio returns using the Sharpe values as reported."""
from decimal import Decimal
from math import isfinite


def required_sharpe(other):
    if isinstance(other, bool) or not isinstance(other, (int, float)) or not isfinite(other):
        return None
    return Decimal(str(other)) * Decimal('1.10')


def correlation_allowed(r, candidate_sharpe=None, counterpart_sharpe=None, comparable=False):
    if not isinstance(r, (int, float)) or not isfinite(r) or not -1 <= r <= 1:
        return False
    if r < .70:
        return True
    if (not comparable or isinstance(candidate_sharpe, bool) or not isinstance(candidate_sharpe, (int, float))
            or not isfinite(candidate_sharpe)):
        return False
    limit = required_sharpe(counterpart_sharpe)
    return limit is not None and limit > 0 and Decimal(str(candidate_sharpe)) >= limit
