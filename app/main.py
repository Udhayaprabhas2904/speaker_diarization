from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import settings
from .database import Base, engine
from .routers import recordings


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(engine)
    yield


app = FastAPI(title="Speaker Diarization System", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8000"], allow_methods=["*"], allow_headers=["*"])
app.include_router(recordings.router, prefix="/api")


@app.get("/api/health")
def health():
    return {"status": "ok"}


# Serve the frontend from the same origin (must be mounted last).
app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
