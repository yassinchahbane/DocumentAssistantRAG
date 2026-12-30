import os
from dotenv import load_dotenv


load_dotenv()

class Config:

    DATABASE_URL = os.getenv(
        "DATABASE_URL",
        "postgresql://rag_user:rag_password@127.0.0.1:5433/rag_db"
    )

    OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama2")


    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    EMBEDDING_DIM = 384

    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50

    TOP_K = 5

    UPLOAD_DIR = "uploads" 
    os.makedirs(UPLOAD_DIR, exist_ok=True)

config = Config()