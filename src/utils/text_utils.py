from typing import Optional

_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}


def parse_number(token: str) -> Optional[int]:
    """Parse '12' or a Roman numeral like 'xii' into an int; None if it is neither."""
    if token.isdigit():
        return int(token)
    total, prev = 0, 0
    for ch in reversed(token.lower()):
        n = _ROMAN.get(ch)
        if n is None:
            return None
        total = total - n if n < prev else total + n
        prev = max(prev, n)
    return total or None
