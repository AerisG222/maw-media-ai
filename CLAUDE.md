# maw-media-ai

Face detection/recognition over a local media library (InsightFace + HDBSCAN +
pgvector), publishing named people to maw-media. Setup and usage: README.md.
Publish design: docs/face-sync.md.

## Map

- `scan-faces.py` - CLI: scan / cluster / suggest / merge-clusters / stats
- `view-clusters-app.py` - Streamlit labelling UI
- `publish-faces.py` - publisher: `status`, `publish --dev|--staging|--prod [--dry-run]`
- `schema.sql` builds fresh DBs; `migrations/` bring existing ones forward - change both
- `setup-db.sh` - Podman Postgres+pgvector: start/stop/psql/backup/upgrade
- `face_cache.py` - the face-crop cache path scheme shared by scanner, app and publisher;
  change paths only here
- `check-gpu.py` (is CUDA usable?), `evaluate-classifier.py`, `queries.sql` - diagnostics

Style: `.editorconfig` (4-space indent, LF); script files are hyphenated, run directly.

## Environment

- venv must be Python 3.14 (`python3.14 -m venv .venv`): onnxruntime-gpu and
  hdbscan publish no cp315 wheels, so a newer distro `python3` breaks it
- every script needs `FACE_SCANNER_DSN` (`setup-db.sh` prints it)
- GPU needs cuDNN on `LD_LIBRARY_PATH` before Python starts - README "CUDA Setup"

## Dependencies

- never name `insightface` in a pip install/upgrade: it pulls CPU `onnxruntime` and
  `opencv-python`, which shadow the GPU/headless builds (INSTALL TRAP in requirements.txt)
- `requirements.lock` is exactly `.venv/bin/pip freeze`; regenerate after any change
- `pip check` always reports insightface needing onnxruntime/opencv-python - expected
- anything on the embedding path (insightface, onnxruntime, opencv): re-embed stored
  faces and compare cosine similarity before committing - method in requirements.txt

## Verifying changes (no test suite)

- `python publish-faces.py publish --dev --dry-run` - builds every payload, sends nothing
- Streamlit: `AppTest.from_file("view-clusters-app.py").run()` and check `.exception`
- `setup-db.sh`: test on a throwaway instance (`CONTAINER_NAME=x VOLUME_NAME=x
  PG_PORT=5444 BACKUP_DIR=/tmp/x ./setup-db.sh ...`), never on `face_scanner_db`

## Gotchas

- only `--prod` stamps `published_revision`; dev/staging send but record nothing
- person names must be unique ignoring case: maw-media's slug is UNIQUE and a
  collision fails the whole `persons/sync` batch as a bare 500 (empty body)
