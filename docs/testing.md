# Тесты: что проверяется и как это работает

## Запуск

```bash
.venv/bin/python -m pytest -q
```

Системный `python` без pytest, поэтому запуск только из `.venv`. Видео-тесты требуют `ffmpeg` и `ffprobe` в `PATH`, иначе они пропускаются (`skipif`).

`tests/conftest.py` задаёт `DATABASE_URL=sqlite://`, если переменная не установлена: тесты подменяют БД на SQLite в памяти, поэтому `.env`, PostgreSQL и `psycopg2` для них не нужны. Зависимости — `requirements.txt`.

`pytest.ini` ограничивает сбор папкой `tests/` (иначе pytest пытается импортировать `gpu/smoke_test.py`, которому нужен torch).

Последний прогон: **104 passed** (2026-12-24, новый `test_room.py` — скрипты комнаты, серии V–Y). Ранее: **98 passed** (2026-12-24, вместе `test_result_parts.py` — загрузка архива частями, `test_splits_expf.py` — наборы серии F, `test_bench_render.py` — замер рендера). Ранее: **89 passed** (2026-12-22; новые: `test_image_storage.py` — имя файла с исходным именем фото, тест `frames.json` в `test_video_upload.py`). Ранее: **86 passed** (2026-12-16; новые: `test_review_fixes.py` — исправления из ревью, `test_eval_seeds.py`, `test_worker_pipeline.py`, плюс тесты `scene.ply`/CORS и скачивания сцены). Ранее: **64 passed** (2026-12-15, чистый venv из `requirements.txt`, без `.env`; Python 3.13, fastapi 0.168.1, sqlalchemy 2.0.59). Ранее: **64 passed** (2026-12-04, после добавления `test_render_server.py`). Ранее: **52 passed** (2026-11-25, после `test_splits.py`). Ранее: **47 passed** (2026-11-25, Python 3.14, fastapi 0.141.1, sqlalchemy 2.0.54, pytest 9.1.1, Arch Linux).

## Как устроено тестовое окружение

Тесты не трогают настоящую PostgreSQL, папку `storage/` и сеть.

| Что в приложении | Чем заменено в тестах | Где |
|---|---|---|
| PostgreSQL | SQLite в памяти (`sqlite+pysqlite:///:memory:` + `StaticPool`, чтобы все сессии видели одну базу); таблицы через `Base.metadata.create_all`, **без Alembic** | фикстуры `db` / `api` |
| Зависимость FastAPI `get_db` | `app.dependency_overrides[get_db]` отдаёт сессию тестовой базы | фикстура `api` |
| `storage/projects/<id>` | временная папка pytest `tmp_path` (подмена `get_project_directory` через `monkeypatch`) | фикстура `api` |
| HTTP-сервер | `fastapi.testclient.TestClient` вызывает приложение в процессе | фикстура `api` |
| Настоящее видео | синтетическое: `ffmpeg -f lavfi -i testsrc=duration=4:size=320x240:rate=30` → 120 кадров | фикстура `test_video` |
| Запрос воркера к backend | `httpx.post` подменён функцией, которая проверяет URL и файл | `test_result_upload.py` |

Следствие: тесты не проверяют специфику PostgreSQL (типы UUID, блокировки при `claim`, миграции Alembic).

## Файлы

### `tests/test_processing_service.py` — очередь задач на уровне сервиса (без HTTP)
Вызывает функции `backend/services/processing_service.py` напрямую.
- `test_processing_job_failure_and_retry`: pending → claim → failed → retry → снова pending.
- `test_cannot_retry_completed_job`: завершённую задачу нельзя перезапустить.
- `test_cannot_fail_pending_job`: нельзя пометить failed задачу, которую никто не взял.
- `test_retry_nonexistent_job`: retry несуществующей задачи → ошибка.

### `tests/test_processing_api.py` — HTTP API статуса и результата задачи
- `GET /processing-jobs/{id}`: существующая завершённая задача и несуществующая (404).
- `GET /processing-jobs/{id}/result`: скачивание после завершения; до завершения → 409; задача завершена, но файла нет → 404 «Result archive not found»; несуществующая задача → 404.

### `tests/test_result_upload.py` — воркер отправляет результат
- `test_upload_result`: `upload_result()` шлёт ZIP на `/processing-jobs/{id}/result` в поле `archive` и проверяет ответ (`raise_for_status`).

### `tests/test_video_upload.py` — загрузка видео и извлечение кадров
- `select_frame_indices` (выбор номеров кадров): номера уникальны и распределены равномерно (параметризация: 120/10, 120/120, 1000/300, 2001/2000, 37/10); не больше, чем кадров в видео.
- `POST /projects/{id}/video`:
  - exactly `frame_count` frames are extracted; if more are requested than exist, all are taken; without `frame_count` the recommended number is used (1 frame per second, from 200 to 300, at most 3 frames per second for a short video); the maximum is 2000;
  - the extracted frames match the chosen numbers: for 3 frames the reference is decoded by a separate `ffmpeg -vf select=eq(n,…)` call and the pixels are compared byte by byte;
  - не видео / картинка без видеопотока → 400; `frame_count` вне диапазона (0, 9, 2001, 5000) → 422; слишком большой файл (лимит в тесте подменён на 1000 байт) → 413, и файл удаляется;
  - неизвестный проект → 404;
  - откат (`test_ffmpeg_failure_rolls_back`, несмотря на имя, ломает **базу данных** после извлечения): статус `failed`, текст ошибки сохранён, в `input/` пусто, записей `ProjectImage` нет;
  - кадры попадают в ZIP `GET /projects/{id}/input`.
- `GET /projects/{id}/videos/{vid}` и `/frames`: статус и список кадров, 404 для неизвестных видео и проекта.
- `GET .../frames/{filename}`: файл отдаётся; **защита от выхода из папки** (path traversal): `../`, URL-кодирование `%2E%2E`, `\`, абсолютный путь, имена не из списка кадров → отказ.
- `GET /ui/`: страница отдаётся (HTML, есть кнопка «Запустить обработку»). Логика страницы не тестируется.

### `tests/test_splits.py` — разбиение снимков на тест и обучающие поднаборы (`gpu/splits.py`)
- `drop_every` убирает k-й, 2k-й, … элемент.
- Тестовые виды = каждый 8-й из отсортированных имён (16 из 128), порядок входа не важен.
- Размеры поднаборов: 112, 101, 90, 79, 68, 57, 46, 35.
- Поднаборы вложены друг в друга и не содержат тестовых видов; результат детерминирован.

### `tests/test_render_server.py` — серверный рендер без GPU (`gpu/render_server.py`)
- Поза → матрица вида: для 3 поз × 3 точек совпадает с three.js 0.187 (`matrixWorldInverse` + поворот сцены на 180° вокруг X, как во вьюере) с точностью 1e-5; эталонные числа посчитаны скриптом на three.js и вписаны в тест.
- Формула `lookAt` из вьюера ставит цель на оптическую ось (x = y = 0, z > 0).
- Матрица K: вертикальное поле зрения как у `PerspectiveCamera.fov`.
- Заголовок PLY: разбор и отказ на не-PLY, ASCII, не-float свойства, отсутствие x.
- Параметры запроса: значения по умолчанию; отказ на отсутствующий параметр, NaN, pitch > 90, ширину > 1920, не-число.
- HTTP-обработчик с подставным рендерером: /health → 200, без токена или с неверным → 403, плохие параметры → 400, неизвестный путь → 404, JPEG + CORS + заголовки времени.

### `tests/test_session.py` — совместный просмотр (`gpu/session.py`)
Обмен состоянием, опоздавшие запросы, выход и таймаут, лимит участников, неверный ввод, HTTP, точка сцены под курсором (`/pick` с поддельной глубиной).

### `tests/test_room.py` — скрипты своей комнаты, серии V–Y (`gpu/run_room.py`, `gpu/room_*.py`)
Нужны `numpy` и `opencv-python-headless`; без numpy пропускается весь файл, без OpenCV только проверка масок.
- Список запусков каждой серии: X и Y вместе дают seed 0 и 1 для каждого N и настройки.
- С подставным скриптом обучения: параметры и переменные окружения доходят до обучения, строка `ROW|` печатается для каждого запуска, лимит времени останавливает новые запуски.
- Вертикаль наклонённой синтетической комнаты находится с точностью 1°.
- Поворот модели не меняет цвет гауссиан (SH) и согласован с их ориентацией.
- Маска находит синий экран и не закрывает остальное.

### `tests/test_frame_selection.py`: choosing sharp video frames (`backend/services/frame_selection.py`)
- In a video where only every tenth frame is sharp, the sharp ones are chosen; a static part keeps a single frame.
- Through the API: files on disk match the frame numbers in `frames.json`; an unknown mode → 422.
- A chosen frame is at most a quarter of a step from the uniform position; noise on a white wall does not count as a duplicate.

### `tests/test_report.py`: reconstruction report (`GET /processing-jobs/{id}/report`)
- Unregistered frames are grouped into video segments with times; the test worker's archive does not break the report.

### `tests/test_geometry.py`, `tests/test_train_options.py`, `tests/test_colmap_options.py`: the `gpu/` scripts
- Fog, holes and correct depth are told apart on simple depth maps.
- The whole `train_3dgs.py` on a CPU with the real gsplat strategies and a simplified renderer: MCMC, absgrad, reset, validation views. Needs torch, gsplat and pycolmap, otherwise skipped. This does not check quality.
- The whole `colmap_reference.py` on a synthetic scene (needs pycolmap and OpenCV).

## What the tests do NOT cover (known gaps)

| Часть | Почему важно |
|---|---|
| `POST /projects`, `POST /projects/{id}/images` | основной путь загрузки снимков |
| HTTP-эндпоинты `process`, `claim`, `complete`, `fail`, `retry`, `POST result` | логика покрыта на уровне сервиса, маршруты и коды ответов — нет |
| `backend/worker/worker.py` кроме `upload_result` (claim, download, extract, основной цикл) | воркер проверялся только ручным прогоном end-to-end |
| `backend/worker/pipeline.py` (`run_colmap`) | COLMAP локально не установлен; проверялся ручным запуском вне этой машины |
| `backend/project_manager.py`, `scripts/upload_dataset.py` | — |
| Миграции Alembic, работа с настоящей PostgreSQL | тесты используют SQLite и `create_all` |
| `frontend/index.html` (JS) | только проверка, что страница отдаётся |
| `gpu/render_server.py`: `load_gaussians`, `Renderer.render`, туннель | нужны CUDA, torch, gsplat — проверяется только прогоном на Kaggle |
| `gpu/room_poses.py`: признаки и сопоставление с масками, обучение в `gpu/run_room.py` | нужны снимки и GPU; построение карты проверено вручную на синтетических данных pycolmap |
| `viewer/` (TypeScript) | свои тесты: `cd viewer && npm test` (`ply.ts`, `metrics.ts`, `remote.ts`, `route.ts`, `tilt.ts`) |
