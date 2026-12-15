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
- **Не проверено:** загрузка `?scene=` в настоящем браузере и рендер на GPU после `--job`.
- Вьюер пока не умеет режим серверного рендера (запросы к `/render`) — это следующий шаг.
