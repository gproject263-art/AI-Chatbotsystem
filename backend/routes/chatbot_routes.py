"""
Chatbot Routes - chatbot_routes.py
REST API endpoints connecting frontend to backend via HTTP.
Handles: /chat, /auth/register, /auth/login, /admin/stats,
         /admin/logs, /admin/intents, /session/history
"""

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, EmailStr
from typing import Optional, List
import uuid
import bcrypt
import logging
from datetime import datetime

from backend.services.response_engine import get_response
from backend.models.ml_model import get_model
from backend.database.db import (
    log_message, log_system_event, get_chat_history,
    get_all_sessions_stats, get_intent_distribution,
    get_system_logs, create_user, get_user_by_email
)

router = APIRouter()

# ── In-memory session store ──────────────────────────────────────────────────
active_sessions: dict = {}  # session_id -> {history, user_id, started}

# ── Pydantic Models ──────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str
    consent: bool = False

class LoginRequest(BaseModel):
    email: str
    password: str

# ── Chat Endpoint ────────────────────────────────────────────────────────────
@router.post("/chat")
async def chat(req: ChatRequest):
    """Main chat endpoint. Processes user message, returns AI response."""
    session_id = req.session_id or str(uuid.uuid4())

    if session_id not in active_sessions:
        active_sessions[session_id] = {"history": [], "started": datetime.now().isoformat()}

    history = active_sessions[session_id]["history"]

    # Log user message
    log_message(session_id, "user", req.message)
    log_system_event("INFO", "chatbot_routes", f"User message received in session {session_id[:8]}")

    # Generate response via NLP pipeline
    result = get_response(req.message, history)

    # Store in session history for context
    history.append({"sender": "user", "message": req.message})
    history.append({
        "sender": "bot",
        "message": result["response"],
        "intent": result["intent"],
        "confidence": result["confidence"]
    })

    # Log bot response with performance metrics
    log_message(
        session_id, "bot", result["response"],
        intent=result["intent"],
        confidence=result["confidence"],
        response_time_ms=result["response_time_ms"]
    )
    log_system_event("INFO", "response_engine",
                     f"Response generated: intent={result['intent']} confidence={result['confidence']}",
                     response_time_ms=result["response_time_ms"])

    return {
        "session_id": session_id,
        "response": result["response"],
        "intent": result["intent"],
        "confidence": result["confidence"],
        "entities": result.get("entities", {}),
        "response_time_ms": result["response_time_ms"],
        "timestamp": datetime.now().isoformat()
    }

# ── Session History ──────────────────────────────────────────────────────────
@router.get("/session/{session_id}/history")
async def get_history(session_id: str):
    """Retrieve full conversation history for a session."""
    history = get_chat_history(session_id)
    return {"session_id": session_id, "messages": history}

# ── Authentication ───────────────────────────────────────────────────────────
@router.post("/auth/register")
async def register(req: RegisterRequest):
    """Register a new user with hashed password (bcrypt - ethical consideration)."""
    if not req.consent:
        raise HTTPException(status_code=400, detail="Informed consent is required to register.")

    password_hash = bcrypt.hashpw(req.password.encode(), bcrypt.gensalt()).decode()
    success = create_user(req.username, req.email, password_hash, consent=req.consent)

    if not success:
        raise HTTPException(status_code=409, detail="Email or username already registered.")

    log_system_event("INFO", "auth", f"New user registered: {req.username} (anonymized)")
    return {"message": "Registration successful!", "username": req.username}

@router.post("/auth/login")
async def login(req: LoginRequest):
    """Authenticate user with bcrypt password verification."""
    user = get_user_by_email(req.email)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    if not bcrypt.checkpw(req.password.encode(), user['password_hash'].encode()):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    session_id = str(uuid.uuid4())
    log_system_event("INFO", "auth", f"User login: ID {user['id']} (anonymized)")
    return {
        "message": "Login successful!",
        "session_id": session_id,
        "username": user['username'],
        "is_admin": bool(user['is_admin'])
    }

# ── Admin Module ─────────────────────────────────────────────────────────────
@router.get("/admin/stats")
async def admin_stats():
    """Admin module: system performance stats and analytics."""
    stats = get_all_sessions_stats()
    intents = get_intent_distribution()
    model = get_model()
    accuracy = model.get_accuracy()

    return {
        "performance": {
            "total_sessions": stats.get("total_sessions", 0),
            "total_messages": stats.get("total_messages", 0),
            "avg_response_ms": round(stats.get("avg_response_ms") or 0, 2),
            "min_response_ms": round(stats.get("min_response_ms") or 0, 2),
            "max_response_ms": round(stats.get("max_response_ms") or 0, 2),
            "model_accuracy_pct": accuracy
        },
        "intent_distribution": intents,
        "active_sessions": len(active_sessions)
    }

@router.get("/admin/logs")
async def admin_logs(limit: int = 50):
    """Admin module: view system logs (reporting module)."""
    logs = get_system_logs(limit)
    return {"logs": logs, "count": len(logs)}

@router.get("/admin/intents")
async def admin_intents():
    """Admin module: view all trained intents."""
    model = get_model()
    return {
        "intents": model.tags,
        "vocabulary_size": len(model.vocabulary),
        "trained": model.trained,
        "accuracy": model.get_accuracy()
    }

# ── Health Check ─────────────────────────────────────────────────────────────
@router.get("/health")
async def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}
