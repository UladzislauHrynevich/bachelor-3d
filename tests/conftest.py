"""SK: Spoločné nastavenie testov.

backend/database/database.py vyžaduje DATABASE_URL už pri importe.
Testy si databázu nahrádzajú vlastnou SQLite v pamäti (override get_db),
preto stačí neškodná predvolená hodnota — testy tak bežia bez .env,
bez PostgreSQL a bez ovládača psycopg2. Ak je DATABASE_URL nastavená, nemení sa.

EN: Common setup of the tests.

backend/database/database.py needs DATABASE_URL already at import.
The tests replace the database with their own SQLite in memory (override of get_db),
so a harmless default value is enough: the tests run without .env,
PostgreSQL and the psycopg2 driver. If DATABASE_URL is set, it does not change.
"""
import os

os.environ.setdefault("DATABASE_URL", "sqlite://")

import pytest  # noqa: E402

from backend import project_manager  # noqa: E402


@pytest.fixture(autouse=True)
def separate_storage(tmp_path_factory, monkeypatch):
    # SK: štart aplikácie uzatvára prerušené videá; testy nesmú siahnuť na skutočný priečinok storage/
    # EN: the start of the application closes interrupted videos; the tests must not touch the real storage/ folder
    monkeypatch.setattr(project_manager, "PROJECTS_DIR", tmp_path_factory.mktemp("projects"))
