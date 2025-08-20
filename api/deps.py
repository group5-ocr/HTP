# api/deps.py
from __future__ import annotations
from typing import Optional
from pydantic import BaseSettings

class Settings(BaseSettings):
    DETECTOR_URL: str = "http://127.0.0.1:8001/detect"  # services/detector/detector_service.py
    APP_VERSION: str = "0.1.0"
    PREPROCESS_VERSION: str = "1.0.0"

    class Config:
        env_file = "configs/.env"
        extra = "ignore"

settings = Settings()

# --- 데모용 인메모리 세션 (운영은 Redis/DB 권장) ---
SESS: dict[str, dict] = {}
