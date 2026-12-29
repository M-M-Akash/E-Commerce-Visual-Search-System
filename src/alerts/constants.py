from enum import StrEnum


class AlertKind(StrEnum):
    QUALITY_DROPPED = "quality_dropped"  # value: the score
    MORE_PAIRS = "more_pairs"  # value: the number of pairs
