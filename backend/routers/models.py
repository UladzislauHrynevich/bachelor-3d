from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from backend.services import model_service

router = APIRouter(prefix="/models", tags=["models"])


@router.get("")
def list_models():
    home = Path.home()
    models = model_service.find_models()
    return {
        "searched": [str(path) for path in model_service.search_directories()],
        "models": [{
            "id": model.id,
            "name": model.name,
            "location": "~/" + str(model.path.relative_to(home)) if model.path.is_relative_to(home) else str(model.path),
            "member": model.member,
            "gaussians": model.gaussians,
            "size_bytes": model.size_bytes,
            "modified": datetime.fromtimestamp(model.modified, timezone.utc),
        } for model in models],
    }


@router.get("/{model_id}/{filename}")
def download_model(model_id: str, filename: str):
    """SK: filename je iba pre viewer, ktorý ho zobrazí a podľa neho overí, či k scéne patrí uložená trasa.

    EN: filename is only for the viewer, which shows it and checks by it whether the stored route belongs to the scene.
    """
    model = model_service.get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    if model.member is None:
        # model na tom istom mieste sa mohol prepísať / the model in the same place may have been overwritten
        return FileResponse(model.path, media_type="application/octet-stream", headers={"Cache-Control": "no-cache"})
    return StreamingResponse(model_service.read_member(model), media_type="application/octet-stream",
                             headers={"Content-Length": str(model.size_bytes), "Cache-Control": "no-cache"})
