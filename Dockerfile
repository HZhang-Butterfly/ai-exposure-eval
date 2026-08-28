FROM python:3.9-slim

WORKDIR /app

# Install dependencies first (layer-cached separately from source code)
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Default port — override with PORT env var or docker-compose
ARG PORT=7860
ENV PORT=${PORT}

EXPOSE ${PORT}

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD curl -f http://localhost:${PORT}/_stcore/health || exit 1

# Run Streamlit — results dirs are expected to be mounted at runtime
CMD streamlit run dashboard.py \
    --server.port=${PORT} \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false
