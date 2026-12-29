#!/bin/sh
# Données M5 (copie Hugging Face, la source d'origine est la compétition Kaggle « M5 Forecasting - Accuracy »)
# et modèle de langage. Environ 330 Mo + 2,1 Go.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/raw models
for f in calendar.csv sales_train_evaluation.csv sell_prices.csv; do
  curl -fL --retry 3 -o data/raw/$f https://huggingface.co/datasets/kashif/M5/resolve/main/$f
done
curl -fL --retry 3 -o models/qwen2.5-3b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
