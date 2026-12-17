import os
import logging
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("meshswap")

# App
app = FastAPI(
    title="MeshSwap API",
    description="MeshSwap-Video Backend API",
    version="1.0.0"
)

# CORS - frontend connection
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
        "message": "MeshSwap API is running!"
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "meshswap-backend",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.get("/api/status")
async def api_status():
    return {
        "backend": "online",
        "engine": "not_connected",
        "supabase": "not_configured",
        "message": "Backend is ready for integration."
    }


@app.get("/api/info")
async def api_info():
    return {
        "project": "MeshSwap-Video",
        "version": "1.0.0",
        "features": [
            "Face Swap API integration",
            "Video Processing integration",
            "Image Processing integration",
            "Supabase integration",
            "MCP integration"
        ]
    }


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception("Unexpected server error")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error"}
    )
