"""SK: Jednoduchá ochrana endpointov, ktoré volá GPU worker.

Ak je nastavená premenná WORKER_TOKEN, endpointy workera vyžadujú hlavičku
`Authorization: Bearer <WORKER_TOKEN>`. Bez nej (lokálny vývoj, testy) sú otvorené.
Potrebné vtedy, keď sa backend zverejní cez tunel, aby sa k nemu dostal worker na Kaggli.

EN: Simple protection of the endpoints called by the GPU worker.

If the variable WORKER_TOKEN is set, the worker endpoints require the header
`Authorization: Bearer <WORKER_TOKEN>`. Without it (local development, tests) they are open.
Needed when the backend is published through a tunnel so that a worker on Kaggle can reach it.
"""
import os
import secrets

from fastapi import Header, HTTPException


def require_worker_token(authorization: str | None = Header(default=None)) -> None:
    token = os.getenv("WORKER_TOKEN")
    if not token:
        return
    expected = f"Bearer {token}"
    if authorization is None or not secrets.compare_digest(authorization, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing worker token",
            headers={"WWW-Authenticate": "Bearer"},
        )
