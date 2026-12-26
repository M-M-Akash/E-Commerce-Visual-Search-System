import os

# On CPU, PyTorch's oneDNN backend caches one entry per input shape and never frees enough of
# them: photos come in many sizes, so the process grew past 2.7 GB. Must be set before torch
# is imported. Measured: no slowdown.
os.environ.setdefault("LRU_CACHE_CAPACITY", "1")
os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "1")
