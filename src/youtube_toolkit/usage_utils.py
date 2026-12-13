"""Aggregate reported token counts, costs and provider times across model requests."""


def sum_reported[N: (int, float)](values: list[N | None]) -> N | None:
    """Missing values make the total unknown because a partial sum would understate usage."""
    present = [value for value in values if value is not None]
    return sum(present) if len(present) == len(values) else None
