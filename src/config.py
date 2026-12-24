"""Central settings. Every tunable value in the project lives here."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VECTOR_DIR = PROJECT_ROOT / "vector_store"
EVAL_DIR = PROJECT_ROOT / "evaluation"

# Readable names used in citations and added to each chunk before embedding.
DOCUMENT_TITLES = {
    "academic_calendar.pdf": "Undergraduate Academic Calendar, Term 2/2026",
    "admissions.pdf": "Bachelor's Degree International Admission",
    "campus_life.pdf": "Campus Life and Transportation",
    "contact_information.pdf": "Contact Information",
    "information_technology.pdf": "BSc Information Technology Brochure",
    "scholarships.pdf": "Scholarships and Financial Aid",
    # The file name says 2024 but the cover page image says 2022.
    "student_handbook_2024.pdf": "Student Handbook (cover dated 2022)",
}

# Chunking. MiniLM reads at most 256 tokens, so chunks must stay below that.
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "120"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Retrieval
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")  # dense | bm25 | hybrid
TOP_K = int(os.getenv("TOP_K", "5"))

# Generation: ollama (local, free) | claude (API) | none (passages only)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-6")
