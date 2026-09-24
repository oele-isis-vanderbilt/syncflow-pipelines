# ---- build stage ----
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.18 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first, so this layer is cached until pyproject/uv.lock change
COPY pyproject.toml uv.lock README.md ./
# Install git so that uv can fetch the syncflow source from GitHub
RUN apt-get update && apt-get install -y git
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra aws,stt

# Then the project itself
COPY . ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --extra aws,stt

# ---- runtime stage ----
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# The CLI exits if --env-file is missing, so ship an empty one.
# Real config arrives via ECS environment variables and secrets.
RUN useradd -m app && mkdir -p /app/data && touch /app/.env && chown -R app /app
USER app

CMD ["syncflow-pipeline", "listen", "--pipeline", "stt", "--env-file", "/app/.env"]