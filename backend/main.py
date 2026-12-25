import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from backend.routers.gpu import router as gpu_router
from backend.routers.models import router as models_router
from backend.routers.projects import router as projects_router
from backend.routers.processing import router as processing_router
from backend.routers.videos import router as videos_router
from backend.services.gpu_service import connection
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


class FreshFiles(StaticFiles):
    """SK: Prehliadač sa pred použitím uloženej stránky opýta, či sa nezmenila. Bez toho si ju nechá podľa odhadu aj
    niekoľko dní a po aktualizácii systému ukazuje starú verziu.

    EN: The browser asks whether a stored page has changed before using it. Without this it keeps the page for an
    estimated time, even days, and shows the old version after an update of the system.
    """
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    close_interrupted_videos()
    yield
    connection.disconnect()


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
app.include_router(gpu_router)
app.include_router(models_router)


@app.get("/", include_in_schema=False)
def open_page():
    return RedirectResponse("/ui/")


app.mount("/ui", FreshFiles(directory="frontend", html=True))

# SK: zostavený viewer (cd viewer && npm run build) z rovnakej adresy ako API, preto netreba CORS ani druhý server;
# kým nie je zostavený, /viewer/ vracia 404
# EN: the built viewer (cd viewer && npm run build) from the same address as the API, so neither CORS nor a second
# server is needed; until it is built, /viewer/ returns 404
VIEWER_DIST = Path(__file__).resolve().parent.parent / "viewer" / "dist"
VIEWER_DIST.mkdir(parents=True, exist_ok=True)
app.mount("/viewer", FreshFiles(directory=VIEWER_DIST, html=True))
