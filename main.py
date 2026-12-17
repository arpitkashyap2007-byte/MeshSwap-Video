import os
import logging
import urllib.request
import urllib.error

from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("meshswap")

app = FastAPI(
    title="MeshSwap-Video API",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def home():
    return {
        "name": "MeshSwap-Video",
        "status": "online",
        "version": "1.1.0"
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.get("/api/status")
async def status():
    return {
        "backend": "online",
        "supabase": "configured" if (
            os.getenv("SUPABASE_URL")
            and os.getenv("SUPABASE_PUBLISHABLE_KEY")
        ) else "not_configured",
        "face_swap_engine": "pending_integration"
    }


@app.get("/api/supabase/status")
async def supabase_status():
    url = os.getenv("SUPABASE_URL", "").rstrip("/")
    key = os.getenv("SUPABASE_PUBLISHABLE_KEY", "")

    if not url or not key:
        return {
            "connected": False,
            "message": "Supabase environment variables missing"
        }

    try:
        request = urllib.request.Request(
            f"{url}/auth/v1/settings",
            headers={"apikey": key},
            method="GET"
        )

        with urllib.request.urlopen(request, timeout=10) as response:
            return {
                "connected": response.status == 200,
                "message": "Supabase connection successful"
            }

    except Exception:
        logger.exception("Supabase connection failed")
        return {
            "connected": False,
            "message": "Supabase connection failed"
        }
