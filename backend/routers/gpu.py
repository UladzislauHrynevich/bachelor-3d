from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend.services.gpu_service import connection
from gpu.tunnel import TunnelError, parse_connect_link

router = APIRouter(prefix="/gpu", tags=["gpu"])


class ConnectionLink(BaseModel):
    link: str


def _status() -> dict:
    return {"state": connection.state, "error": connection.error}


@router.get("/connection")
def get_connection():
    return _status()


@router.post("/connection")
def open_connection(data: ConnectionLink, request: Request):
    try:
        parse_connect_link(data.link)
    except ValueError:
        raise HTTPException(status_code=422, detail="This is not a link from the notebook: https://….trycloudflare.com#worker:…")
    try:
        connection.connect(data.link, request.scope["server"][1])
    except (TunnelError, OSError) as error:
        raise HTTPException(status_code=502, detail=f"The connection program could not be started: {error}")
    return _status()


@router.delete("/connection")
def close_connection():
    connection.disconnect()
    return _status()
