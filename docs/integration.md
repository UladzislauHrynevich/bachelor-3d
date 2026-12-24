# Связка: бэкенд → сцена → вьюер / сервер рендера

```
POST /projects/{id}/process        создать задачу
worker / Kaggle → POST /processing-jobs/{job_id}/result   result.zip (внутри …/point_cloud.ply)
POST /processing-jobs/{job_id}/complete
GET  /processing-jobs/{job_id}/scene.ply                  сцена 3DGS из result.zip
        ├─► viewer (клиентский рендер):  http://localhost:5173/?scene=<url scene.ply>
        └─► gpu/render_server.py (серверный рендер):  --job <job_id> --backend <url>
```

## Бэкенд

`GET /processing-jobs/{job_id}/scene.ply` — отдаёт `point_cloud.ply` из `result.zip` завершённой задачи.
При первом запросе файл распаковывается рядом с архивом (`storage/<project>/result/<job>/scene.ply`),
дальше отдаётся с диска. Если в архиве несколько `point_cloud.ply`, берётся самый неглубокий.

| Код | Когда |
| --- | --- |
| 200 | сцена отдана |
| 404 | задачи нет / нет `result.zip` / в архиве нет `point_cloud.ply` |
| 409 | задача ещё не `completed` |
| 422 | `result.zip` повреждён |

CORS: разрешены источники из переменной `VIEWER_ORIGINS` (через запятую, по умолчанию
`http://localhost:5173` — Vite dev server), только GET.

## Вьюер

```bash
uvicorn backend.main:app --reload            # бэкенд на :8000
cd viewer && npm run dev                     # вьюер на :5173
# в браузере:
http://localhost:5173/?scene=http://127.0.0.1:8000/processing-jobs/<job_id>/scene.ply
```

Сцена скачивается `fetch`-ем и дальше идёт тем же путём, что и файл с диска (парсинг PLY, обрезка, замеры).

## Сервер рендера

```bash
python gpu/render_server.py point_cloud.ply                                   # как раньше, локальный файл
python gpu/render_server.py --job <job_id> --backend http://<бэкенд>:8000      # скачать сцену с бэкенда
```

На Kaggle бэкенд на `localhost` недоступен — нужен публичный адрес бэкенда (туннель) или
по-старому загрузить `.ply` как датасет.

## Что проверено, а что нет

- pytest: эндпоинт `scene.ply` (распаковка, кэш, 404/409), CORS, скачивание сцены сервером
  рендера с локального HTTP-сервера.
- viewer: `tsc --noEmit`, `npm test`.
- **Не проверено:** рендер на GPU после `--job`.
- Серверный режим во вьюере (`?render=`) есть с 16.12 — см. [viewer.md](viewer.md).

## Воркер на Kaggle/Colab (16.12.2026)

```bash
# 1. на машине с бэкендом
uvicorn backend.main:app

# 2. в Colab: gpu/colab_worker.ipynb, ячейка 3 печатает готовую команду
# 3. на машине с бэкендом, из корня репозитория, во втором терминале
python scripts/connect_gpu.py 'https://….trycloudflare.com#worker:…'
```

Соединение открывает домашний компьютер: HTTPS на порт 443 (WebSocket, программа chisel, скачивается сама в `~/.cache/bachelor3d`). Cloudflare quick tunnel работает на стороне ноутбука. Раньше cloudflared запускался дома, а ему нужен исходящий порт 7844: 22.12 сеть его блокировала, после повторов Cloudflare отвечал 429. Бэкенд больше не виден из интернета: доступ к нему есть только у процессов внутри ноутбука. После обрыва связь восстанавливается сама, воркер повторяет запросы около 5 минут. Если ноутбук напечатал новую команду, старую остановить и запустить новую. Код: `gpu/tunnel.py`.

Без ноутбука, если адрес бэкенда доступен напрямую:

```bash
pip install gsplat==1.5.3 pycolmap-cuda12==4.2.1 httpx
BACKEND_URL=<адрес> WORKER_TOKEN=<строка> WORKER_PIPELINE=3dgs python -m backend.worker.worker
```

| Переменная | Где | Смысл |
| --- | --- | --- |
| `WORKER_TOKEN` | бэкенд и воркер | если задана, `claim`, `result`, `complete`, `fail` и `GET /projects/{id}/input` требуют `Authorization: Bearer <токен>`; без неё всё открыто (локально, тесты) |
| `JOB_STALE_HOURS` | бэкенд | задача в `processing` дольше этого (по умолчанию 12 ч — лимит сессии Kaggle) при следующем `claim` возвращается в очередь, старый результат стирается |
| `BACKEND_URL`, `WORKER_WORKSPACE` | воркер | адрес бэкенда, рабочая папка |
| `WORKER_PIPELINE` | worker | `test` (default): only `metadata.json`; `3dgs`: `backend/worker/pipeline.py`: `gpu/colmap_reference.py` → the largest model → `gpu/train_3dgs.py` |
| `TRAIN_STEPS`, `TRAIN_DOWNSCALE` | worker | 30000 and `auto` (long side about 1000 px: 1080p → 2, 4K → 4) |
| `STRATEGY` | worker | default `{"grow_grad2d": 0.0004}`, the best setting tested so far (series G and X) |
| `DENSIFY`, `OPACITY_REG`, `SCALE_REG` | worker | densification method `default` / `mcmc` and regularizers, described in `gpu/train_3dgs.py`; not yet tested on a GPU |
| `FEATURES` | worker | `sift` (default) or `aliked` for low-texture scenes; `aliked` is untested |
| `LEVEL_SCENE` | worker | `1`: the finished scene is rotated upright, the rotation is stored in `scene_transform.json` |

Готовый ноутбук для Colab: `gpu/colab_worker.ipynb`. Архив воркер отправляет частями по 50 МБ (`POST /processing-jobs/{id}/result/parts`): после обрыва повторяется только одна часть.

`result.zip` for `3dgs`: `point_cloud.ply`, `metrics.json`, `renders/*.png`, `colmap_run.json`, `scene_transform.json`, `logs/colmap.log`, `logs/train.log`, `logs/level.log`.

Проверено: полный путь с `WORKER_PIPELINE=test` и токеном (бэкенд на SQLite, worker через HTTP: 401 без токена, claim → input.zip → result → completed). Конвейер `3dgs` проверен тестами с подменой обоих GPU-шагов (`tests/test_worker_pipeline.py`); **на настоящем GPU ещё не запускался.**

Соединение проверено 24.12 на одной машине без Cloudflare: настоящие chisel, бэкенд и воркер, архив 120 МБ, связь оборвана перед отправкой и восстановлена через 12 с, файл дошёл без изменений. **Через настоящий quick tunnel из Colab не проверено.**
