# bachelor-3d

Interaktívna syntéza nových pohľadov (novel view synthesis) pomocou 3D Gaussian Splatting —
backend na správu projektov a úloh, GPU skripty (COLMAP, gsplat) a webový prehliadač.

## Inštalácia (backend)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # nastaviť DATABASE_URL na PostgreSQL
alembic upgrade head
uvicorn backend.main:app --reload   # Swagger: http://127.0.0.1:8000/docs
```

## Testy

```bash
pytest                      # nepotrebuje PostgreSQL ani .env (pozri tests/conftest.py)
cd viewer && npm install && npm test
```

## GPU (Colab / Kaggle)

```bash
pip install -r requirements-gpu.txt   # PyTorch s CUDA je na platforme už nainštalovaný
python gpu/smoke_test.py              # rasterizácia + backward na CUDA
```

Podrobnosti: [`docs/`](docs/), formát experimentov: [`experiments/README.md`](experiments/README.md).
