from enum import StrEnum


class Slot(StrEnum):
    """Which embedding column of `positive_image` holds a version's vectors."""

    A = "a"
    B = "b"


class VersionState(StrEnum):
    """preparing → live ⇄ previous → retired. A cancelled version goes straight to retired.

    There is at most one of each, except retired. All but retired ones are "in use": the
    worker gives every new photo a vector for each of them."""

    PREPARING = "preparing"  # the worker is embedding the products with it
    LIVE = "live"  # search uses it
    PREVIOUS = "previous"  # kept up to date, to go back to at once
    RETIRED = "retired"  # its column may hold another version's vectors


PUBLISHED_VERSION = 1  # the encoder as its author published it; created by the migration
