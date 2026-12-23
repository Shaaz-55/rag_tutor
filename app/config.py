import os
from pathlib import Path

DATA = Path(os.getenv("DATA_DIR", "data"))
FAKE_MODELS = os.getenv("FAKE_MODELS") == "1"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
MAX_BYTES = int(os.getenv("MAX_PDF_MB", "20")) * 1024**2
TOP_K = 4
WORDS = 140
MIN_SIM = float(os.getenv("MIN_SIM", "0.67895"))
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.76994"))
# Only select this model when it is already installed. CHAT_MODEL overrides both.
MATH_MODEL = os.getenv("MATH_MODEL", os.getenv("CHAT_MODEL", "gemma4:latest"))
