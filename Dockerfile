# GraphRAG Enterprise QA website: rule-based tables + documents modes,
# no model downloads.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

# Everything the site needs; .dockerignore keeps out tests, venvs and git.
COPY . .

# Documents mode reads the 60 committed Wikipedia articles in data_docs/.
# If they're missing from the build context, download them instead.
RUN test -f data_docs/corpus.json || python fetch_corpus.py

RUN useradd --create-home appuser
USER appuser

# Most hosts (Render, Railway, Fly, Cloud Run) set $PORT.
# Memory: the running container uses about 390 MB with both modes loaded
# (measured with docker stats). It runs under a 512 MB limit; 1 GB leaves headroom.
ENV PORT=8000
EXPOSE 8000
# `exec` makes uvicorn PID 1 so it receives SIGINT/SIGTERM: without it, sh
# stays PID 1, ignores Ctrl+C, and `docker stop` waits 10 s before killing.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
