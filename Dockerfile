FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NODE_OPTIONS="--max-old-space-size=128"

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    gnupg \
    && curl -fsSL https://deb.nodesource.com/setup_24.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv && \
    npm install -g @modelcontextprotocol/server-filesystem

WORKDIR /app

RUN mkdir -p /app/external /app/data /app/student_workspace /app/storage && \
    git clone --depth 1 https://github.com/xingyulu23/Academix.git /app/external/Academix && \
    uv sync --directory /app/external/Academix && \
    git clone --depth 1 https://github.com/serpapi/serpapi-mcp.git /app/external/serpapi-mcp && \
    uv sync --directory /app/external/serpapi-mcp --frozen --no-dev && \
    (uv run --directory /app/external/serpapi-mcp --frozen --no-dev python build-engines.py || true)

COPY requirements.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements.txt

COPY research_mentor ./research_mentor
COPY server ./server
COPY frontend ./frontend
COPY data ./data
COPY student_workspace ./student_workspace

EXPOSE 8000

CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
