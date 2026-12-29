EMBEDDING_DIM = 128
# What Swin returns for a photo. The last layer turns it into the embedding.
SWIN_OUTPUT_DIM = 1024
# Square input size the product embeddings were computed with; queries must match.
ENCODER_INPUT_SIZE = 224

# Files written by `python -m src.ml.export` into ML_ONNX_DIR.
DETECTOR_ONNX = "detector.onnx"
ENCODER_ONNX = "encoder.onnx"  # Swin only, without the last layer
LAST_LAYER_FILE = "last_layer.safetensors"  # as published
ONNX_SOURCE_FILE = "source.json"
