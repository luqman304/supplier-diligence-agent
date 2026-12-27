FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e . && useradd --create-home app && mkdir -p data && chown -R app /app
COPY evals/results.json* ./evals/
USER app
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["sh", "-c", "uvicorn --factory diligence.api:create_app --host 0.0.0.0 --port ${PORT:-8000}"]
