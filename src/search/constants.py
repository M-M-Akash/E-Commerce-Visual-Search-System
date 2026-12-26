DEFAULT_TOP_K = 5
MAX_TOP_K = 50
# Extra neighbours fetched from Qdrant to make up for hits that Postgres filters out
# (deleted / re-indexing images whose point hasn't been removed yet).
OVERFETCH = 5
