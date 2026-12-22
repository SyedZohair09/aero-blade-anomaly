# AI-Assisted Visual Anomaly Detection and Context-Aware Inspection of Aero-Engine Blades

Scaffolded project workspace for the final-year AIML project (Windows 11 / RTX 3050 6GB).

## Folder Overview

- `dataset/` — Existing `AeBAD_S/` and `AeBAD_V/` datasets (keep untouched).
- `knowledge_base/` — Aircraft Maintenance Manual (AMM) PDFs/Markdown and vector database.
- `experiments/` — YAML configs (`configs/`), Kaggle/Colab notebooks (`notebooks/`), and saved outputs (`results/`).
- `models/` — Training and evaluation scripts for PatchCore (`patchcore/`), EfficientAD (`efficientad/`), and MMR (`mmr/`).
- `src/` — Core modules: dataset loading (`data/`), inference (`inference/`), metrics (`evaluation/`), VLM reasoning (`vlm/`), AMM retrieval (`rag/`), and PDF reporting (`reporting/`).
- `backend/` — FastAPI app (`main.py`), API routes (`routers/`), orchestration pipeline (`services/`), and SQLite/SQLAlchemy persistence (`db/`).
- `frontend/` — React + Tailwind MRO Command Center UI.
- `tests/` — Unit and integration tests.
