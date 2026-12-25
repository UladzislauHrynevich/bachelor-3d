# bachelor-3d

Interaktívna syntéza nových pohľadov (novel view synthesis) pomocou 3D Gaussian Splatting —
backend na správu projektov a úloh, GPU skripty (COLMAP, gsplat) a webový prehliadač.

## Inštalácia (backend)

Treba Python 3.13 alebo novší, PostgreSQL a FFmpeg (`ffmpeg`, `ffprobe`).

Raz vytvoriť používateľa a databázu (PostgreSQL musí bežať; heslo si zvoľ len z písmen a číslic, príkaz sa naň opýta dvakrát):

```bash
sudo -u postgres createuser --pwprompt bachelor3d
sudo -u postgres createdb --owner=bachelor3d bachelor3d
```

Na Arch Linuxe treba po inštalácii balíka PostgreSQL najprv pripraviť a spustiť:

```bash
sudo -u postgres initdb -D /var/lib/postgres/data
sudo systemctl enable --now postgresql
```

Potom v priečinku repozitára:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # v DATABASE_URL nahradiť PASSWORD zvoleným heslom
alembic upgrade head
(cd viewer && npm install && npm run build)   # viewer pre tlačidlo „Open in viewer“, treba Node.js
uvicorn backend.main:app --reload   # stránka: http://127.0.0.1:8000/ui/, Swagger: http://127.0.0.1:8000/docs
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
