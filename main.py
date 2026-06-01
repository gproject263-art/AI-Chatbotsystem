"""
main.py - FastAPI Application Server
AI-Powered Chatbot for Automated Customer Support
Multimedia University of Kenya - CIT BSc Computer Technology
"""

import logging
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.database.db import init_db, log_system_event
from backend.routes.chatbot_routes import router
from backend.models.ml_model import get_model

# Structured logging (as specified in Section 3.4 - System Logs)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(module)s: %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(os.path.dirname(__file__), 'logs', 'app.log'), mode='a')
    ]
)

os.makedirs(os.path.join(os.path.dirname(__file__), 'logs'), exist_ok=True)

app = FastAPI(
    title="AI-Powered Customer Support Chatbot",
    description="Digitalized AI Automated Customer Support Chatbot - Multimedia University of Kenya",
    version="1.0.0"
)

# CORS - allow frontend to communicate with backend via REST API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount frontend static files
frontend_path = os.path.join(os.path.dirname(__file__), 'frontend')
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")

# Include API routes
app.include_router(router, prefix="/api")

@app.get("/")
async def serve_frontend():
    index_path = os.path.join(os.path.dirname(__file__), 'frontend', 'index.html')
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "AI Chatbot API running. Frontend not found."}

@app.on_event("startup")
async def startup():
    logging.info("=" * 50)
    logging.info("AI-Powered Customer Support Chatbot Starting Up")
    logging.info("Multimedia University of Kenya - CIT BSc")
    logging.info("=" * 50)
    # Initialize SQLite database
    init_db()
    # Pre-train ML model
    model = get_model()
    logging.info(f"ML Model ready. Accuracy: {model.get_accuracy()}%")
    log_system_event("INFO", "main", "Application started successfully")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
