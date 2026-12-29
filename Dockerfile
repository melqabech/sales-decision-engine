# Image de l'API et de l'application. Les prévisions sont déjà calculées : ni PyTorch ni JAX ici.
# Première étape : compiler llama.cpp, avec des réglages valables sur tout processeur x86-64 récent.
FROM python:3.13 AS build
COPY requirements-app.txt .
RUN CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_OPENMP=OFF" pip install --no-cache-dir --prefix=/install -r requirements-app.txt

FROM python:3.13-slim
COPY --from=build /install /usr/local
WORKDIR /app
COPY src src
COPY api api
COPY app app
COPY .streamlit .streamlit
COPY reports reports
COPY data/processed/state.npz data/processed/state.npz
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/tmp/numba LLM_PATH=/models/qwen2.5-3b-instruct-q4_k_m.gguf
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
