#!/usr/bin/env bash
set -e

REPO_URL="https://github.com/Raoni1984/prev_qualit_eau.git"

mkdir -p data/raw data/processed data/features \
         notebooks \
         src/ingestion src/preprocessing src/features src/training src/evaluation src/serving src/monitoring \
         tests configs monitoring reports .github/workflows

touch src/__init__.py \
      src/ingestion/__init__.py src/ingestion/ingest.py \
      src/preprocessing/__init__.py src/preprocessing/preprocess.py \
      src/features/__init__.py src/features/build_features.py \
      src/training/__init__.py src/training/train.py \
      src/evaluation/__init__.py src/evaluation/evaluate.py \
      src/serving/__init__.py src/serving/app.py \
      src/monitoring/__init__.py src/monitoring/drift.py \
      tests/test_pipeline.py \
      configs/config.yaml \
      Dockerfile docker-compose.yml requirements.txt .env.example README.md

cat << 'EOF' > .gitignore
__pycache__/
*.py[cod]
.venv/
venv/
.env
mlruns/
*.log
data/raw/*
!data/raw/.gitkeep
EOF

touch data/raw/.gitkeep data/processed/.gitkeep data/features/.gitkeep

git init -b main
git add .
git commit -m "chore: init project structure for water quality MLOps"
git remote add origin "$REPO_URL"
git push -u origin main