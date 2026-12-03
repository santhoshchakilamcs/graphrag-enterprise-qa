# GraphRAG Enterprise QA website: rule-based mode, no model downloads.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

COPY src/ src/
COPY data/ data/
COPY app/ app/
COPY results.json results.json

RUN useradd --create-home appuser
USER appuser

# Most hosts (Render, Railway, Fly, Cloud Run) set $PORT.
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
