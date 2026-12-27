DEFAULT_TOP_K = 5
MAX_TOP_K = 50
# Extra neighbours fetched from Qdrant to make up for hits that Postgres filters out
# (deleted / re-indexing photos whose point hasn't been removed yet).
OVERFETCH = 5
# Also fetched, because several photos of one product count as one match.
PHOTOS_PER_PRODUCT = 3
