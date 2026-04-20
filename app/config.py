import os
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD")
PINECONE_REGION = os.getenv("PINECONE_REGION")
INDEX_NAME = os.getenv("INDEX_NAME")

if not PINECONE_API_KEY or not GOOGLE_API_KEY:
    raise ValueError("Missing API keys in .env")
