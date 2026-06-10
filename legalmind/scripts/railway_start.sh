#!/usr/bin/env sh
set -e

alembic upgrade head

if [ "${SEED_ON_STARTUP}" = "true" ] || [ "${SEED_ON_STARTUP}" = "1" ]; then
  python scripts/seed_cases.py
fi

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
