def get_fraction_digits_num(price: float) -> int:
    """
    Return number of fractional digits for price rounding
    depending on its absolute value.

    Mirrors legacy PHP getFractionDigitsNum() logic.
    """
    if price >= 100:
        return 2
    elif price >= 10:
        return 2
    elif price >= 2:
        return 2
    elif price >= 1:
        return 3
    elif price >= 0.1:
        return 4
    elif price >= 0.01:
        return 5
    elif price >= 0.001:
        return 6
    elif price >= 0.0001:
        return 7
    elif price >= 0.00001:
        return 8
    elif price >= 0.000001:
        return 9
    elif price >= 0.0000001:
        return 10
    elif price >= 0.00000001:
        return 11
    else:
        # на всякий случай
        return 12


def round_price(value: float) -> float:
    """
    Round price according to adaptive fractional digits logic.
    """
    digits = get_fraction_digits_num(abs(value))
    return round(value, digits)

