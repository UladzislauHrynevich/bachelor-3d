import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.routers.projects import router as projects_router
from backend.routers.processing import router as processing_router
from backend.routers.videos import router as videos_router
from backend.services.video_service import close_interrupted_videos

# SK: Pôvod webového viewera (Vite dev server), ktorý smie čítať scény z API.
# Viac pôvodov oddeľ čiarkou, napr. VIEWER_ORIGINS="http://localhost:5173,https://moj-viewer.example".
# EN: Origins of the web viewer (Vite dev server) that may read scenes from the API. Separate several origins with a
# comma, e.g. VIEWER_ORIGINS="http://localhost:5173,https://my-viewer.example".
VIEWER_ORIGINS = [
    origin.strip()
    for origin in os.getenv("VIEWER_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    close_interrupted_videos()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=VIEWER_ORIGINS,
    allow_methods=["GET"],
    allow_headers=["*"],
)

app.include_router(projects_router)
app.include_router(processing_router)
app.include_router(videos_router)
app.mount("/ui", StaticFiles(directory="frontend", html=True))
