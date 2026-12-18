FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt
COPY . .
ENV SIGNCONNECT_MODELS_DIR=/models
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --retries=5 \
  CMD curl -fsS http://localhost:8765/health || exit 1
CMD ["python", "inference/web_server.py", "--host", "0.0.0.0", "--port", "8765", "--workers", "4", "--max-sessions", "64", "--cpu"]
