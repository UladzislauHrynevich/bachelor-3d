# bachelor-3d

Interaktívna syntéza nových pohľadov (novel view synthesis) pomocou 3D Gaussian Splatting —
backend na správu projektov a úloh, GPU skripty (COLMAP, gsplat) a webový prehliadač.

## Spustenie

Treba Linux, Python 3.13 alebo novší, PostgreSQL, FFmpeg, Git a Node.js. Na Arch Linuxe:

```bash
sudo pacman -S --needed python postgresql ffmpeg git nodejs npm
sudo -u postgres initdb -D /var/lib/postgres/data    # iba pri prvej inštalácii PostgreSQL
sudo systemctl enable --now postgresql
```

Potom raz v priečinku repozitára:

```bash
python scripts/start.py --install
```

Skript pripraví `.venv`, databázu, súbor `.env` aj viewer a zariadi, aby sa systém spúšťal sám po prihlásení. Odvtedy stačí otvoriť **http://localhost:8000/** alebo ikonu „Bachelor 3D“ v ponuke. Pri každom štarte sa stiahne nová verzia z vetvy `main`; vlastné zmeny a iné vetvy skript nemení. Zrušenie: `python scripts/start.py --uninstall`.

Bez inštalácie, iba teraz a v tomto termináli: `python scripts/start.py`. Swagger: http://localhost:8000/docs.

**GPU:** na stránke je odkaz na notebook v Colabe. Zvoľ Runtime → Run all, klikni na odkaz, ktorý notebook vypíše, a stlač Connect. Metódu trénovania (Standard alebo MCMC) vyberieš na stránke pri spustení úlohy, rozdiel opisuje [`docs/integration.md`](docs/integration.md).

<details>
<summary>Ručná inštalácia</summary>

```bash
sudo -u postgres createuser --pwprompt bachelor3d
sudo -u postgres createdb --owner=bachelor3d bachelor3d
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # v DATABASE_URL nahradiť PASSWORD zvoleným heslom
alembic upgrade head
(cd viewer && npm ci && npm run build)
uvicorn backend.main:app --reload
```

Po každom `git pull` zopakuj `pip install -r requirements.txt`, `alembic upgrade head` a zostavenie viewera. `scripts/start.py` to robí sám.

</details>

## Testy

```bash
pytest                      # nepotrebuje PostgreSQL ani .env (pozri tests/conftest.py)
(cd viewer && npm ci && npm test)
```

Testy, ktoré potrebujú pycolmap, OpenCV, PyTorch alebo chisel, sa bez nich preskočia. Ako spustiť aj tie: [`docs/testing.md`](docs/testing.md).

## GPU (Colab / Kaggle)

```bash
pip install -r requirements-gpu.txt   # PyTorch s CUDA je na platforme už nainštalovaný
python gpu/smoke_test.py              # rasterizácia + backward na CUDA
```

## Zopakovanie experimentov

[`docs/experiments.md`](docs/experiments.md): dataset, pózy kamier, trénovacie podmnožiny, príkazy pre každú sériu a vyhodnotenie. Čo ide overiť bez GPU: podmnožiny snímok a PSNR každého testovacieho pohľadu v [`docs/data/psnr_per_view.csv`](docs/data/psnr_per_view.csv).

## Dokumentácia

| Súbor | Obsah |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | časti systému, dáta, API, prehľad sérií |
| [`docs/integration.md`](docs/integration.md) | worker, pripojenie GPU notebooku, porovnanie rekonštrukcií |
| [`docs/viewer.md`](docs/viewer.md) | prehliadač: ovládanie, merania, vykresľovanie na serveri, spoločná prehliadka |
| [`docs/experiments.md`](docs/experiments.md) | zopakovanie experimentov |
| [`docs/testing.md`](docs/testing.md) | čo testy kontrolujú a čo nie |

Prehliadač bez inštalácie (iba program, bez scén): https://uladzislauhrynevich.github.io/bachelor-3d/
