FROM node:24-bookworm-slim AS node_runtime

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NODE_OPTIONS="--max-old-space-size=128"

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    libstdc++6 \
    libatomic1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=node_runtime /usr/local/bin/node /usr/local/bin/node
COPY --from=node_runtime /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -sf /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm && \
    ln -sf /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx && \
    node --version && npm --version && npx --version

RUN pip install --no-cache-dir uv && \
    npm install -g @modelcontextprotocol/server-filesystem && \
    test -x /usr/local/bin/mcp-server-filesystem

WORKDIR /app

RUN mkdir -p /app/external /app/data /app/student_workspace /app/storage && \
    git clone --depth 1 https://github.com/xingyulu23/Academix.git /app/external/Academix && \
    uv sync --python /usr/local/bin/python --directory /app/external/Academix --no-dev && \
    test -x /app/external/Academix/.venv/bin/academix && \
    git clone --depth 1 https://github.com/serpapi/serpapi-mcp.git /app/external/serpapi-mcp

COPY requirements.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements.txt

COPY research_mentor ./research_mentor
COPY server ./server
COPY frontend ./frontend
COPY data ./data
COPY student_workspace ./student_workspace

EXPOSE 8000

CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
