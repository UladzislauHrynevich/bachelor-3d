"""Spoločné nastavenie testov.

backend/database/database.py vyžaduje DATABASE_URL už pri importe.
Testy si databázu nahrádzajú vlastnou SQLite v pamäti (override get_db),
preto stačí neškodná predvolená hodnota — testy tak bežia bez .env,
bez PostgreSQL a bez ovládača psycopg2. Ak je DATABASE_URL nastavená, nemení sa.
"""
import os

os.environ.setdefault("DATABASE_URL", "sqlite://")
