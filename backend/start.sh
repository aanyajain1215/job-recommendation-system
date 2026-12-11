#!/bin/sh
# Production start (e.g. Render): migrate, optionally seed demo data, serve on $PORT.
# Local Docker keeps using the Dockerfile CMD.
set -e
alembic upgrade head
if [ "${SEED_DEMO:-false}" = "true" ]; then
  python -m scripts.seed_demo
fi
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
