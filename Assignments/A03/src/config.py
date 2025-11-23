import os
from dotenv import load_dotenv 

_ = load_dotenv()  # Load environment variables from .env file    

# Environment-driven configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TESSERACT_CMD = os.getenv("TESSERACT_CMD")
TESSDATA_PREFIX = os.getenv("TESSDATA_PREFIX")

# Embeddings / models
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

# FAISS / index settings
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "faiss_index.bin")
METADATA_STORE = os.getenv("METADATA_STORE", "metadata.json")

# Data folders
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Task_1", "Data")
EXTRACTED_DIR = os.getenv("EXTRACTED_DIR", os.path.join(os.path.dirname(__file__), "..", "data", "extracted"))
