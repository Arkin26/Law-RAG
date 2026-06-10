# Project Status

**Current phase:** Case management + UI (v0.2)

**Tests:** `pytest tests/ -v` → run full suite (~2 min excluding Docker opt-in tests)

| Phase | Status |
|-------|--------|
| Phase 1 — Scaffold & Infrastructure | Complete |
| Phase 2 — Document Models & DB | Complete |
| Phase 3 — PDF Ingestion Pipeline | Complete |
| Phase 4 — Query Pipeline & Streaming | Complete |
| Phase 5 — Production Readiness | Complete (Docker tests opt-in) |
| Case Management + Frontend UI | Complete |

**New in v0.2:**
- `cases` table with document grouping per case
- `POST/GET/DELETE /cases` endpoints
- Upload requires `case_id`; queries scoped to case via Qdrant filter
- `frontend/index.html` — Linear-style single-page UI at `/`
- `scripts/seed_cases.py` — 3 cases, 15 reportlab PDFs

**Seed data:**
```bash
alembic upgrade head
python scripts/seed_cases.py
```

**Skipped (opt-in):** `test_1` and `test_2` in `test_phase5.py` — run with `RUN_DOCKER_TESTS=1`.

**Before deploy:**
- [ ] Set real `GROQ_API_KEY` in `.env`
- [ ] Run `python scripts/seed_cases.py` for demo data
- [ ] Open `http://localhost:8000` for the UI
