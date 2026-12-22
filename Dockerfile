# Minimal offline-capable container for MemPilot-AI (stdlib-only, no heavy deps).
FROM python:3.12-slim-trixie

WORKDIR /app
COPY pyproject.toml ./
COPY mempilot/ ./mempilot/
COPY tests/ ./tests/

RUN useradd -m -u 1000 mempilot && chown -R mempilot:mempilot /app
USER mempilot

CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]
