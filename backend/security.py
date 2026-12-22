"""Jednoduchá ochrana endpointov, ktoré volá GPU worker.

Ak je nastavená premenná WORKER_TOKEN, endpointy workera vyžadujú hlavičku
`Authorization: Bearer <WORKER_TOKEN>`. Bez nej (lokálny vývoj, testy) sú otvorené.
Potrebné vtedy, keď sa backend zverejní cez tunel, aby sa k nemu dostal worker na Kaggli.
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
