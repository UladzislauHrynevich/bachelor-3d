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

**GPU:** na stránke je odkaz na notebook v Colabe. Zvoľ Runtime → Run all, klikni na odkaz, ktorý notebook vypíše, a stlač Connect.

<details>
<summary>Ručná inštalácia</summary>

```bash
sudo -u postgres createuser --pwprompt bachelor3d
sudo -u postgres createdb --owner=bachelor3d bachelor3d
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # v DATABASE_URL nahradiť PASSWORD zvoleným heslom
alembic upgrade head
(cd viewer && npm install && npm run build)
uvicorn backend.main:app --reload
```

</details>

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
