FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . \
    && useradd --create-home app \
    && install -d -o app /data
USER app

ENV PYTHONUNBUFFERED=1 BIND_HOST=0.0.0.0
ENTRYPOINT ["shop-assistant"]
