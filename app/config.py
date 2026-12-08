import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# PostgreSQL is the default; set DATABASE_URL in .env to override
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg2://soil:soil@localhost:5432/soildb"
)
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
EVIDENCE_DIR = Path(os.getenv("EVIDENCE_DIR", "uploads/evidence"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_EVIDENCE_MB = int(os.getenv("MAX_EVIDENCE_MB", "10"))

# Authentication & Security
JWT_SECRET_KEY = os.getenv(
    "JWT_SECRET_KEY", "soilsense-ai-insecure-development-secret-key-change-in-production-12345"
)
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))

# Google OAuth 2.0 / OpenID Connect
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
GOOGLE_REDIRECT_URI = os.getenv(
    "GOOGLE_REDIRECT_URI", "http://localhost:8000/api/auth/google/callback"
).strip()

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}
ALLOWED_FORMATS = {"JPEG", "PNG"}   # checked against the real file content, not the filename
MIN_SIDE_PX = 100                   # reject images smaller than this
MAX_SIDE_PX = 1600                  # larger images are downscaled
MAX_PIXELS = 50_000_000             # decompression-bomb guard
BLUR_THRESHOLD = 60.0               # Laplacian variance below this -> "blurry" warning
JPEG_QUALITY = 90
MODEL_INPUT_SIZE = 224              # CNN input size used by preprocessing
ANALYSIS_CNN_CONFIDENCE_THRESHOLD = float(os.getenv("ANALYSIS_CNN_CONFIDENCE_THRESHOLD", "0.60"))
