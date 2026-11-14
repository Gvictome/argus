# ARGUS lab console (prototype 2). Built from the repo root by
# central_server/docker-compose.lab.yml. Lab only.
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir "fastapi>=0.109" "uvicorn[standard]>=0.27" "pydantic>=2.5" "numpy>=2.2,<3"
COPY src/__init__.py src/__init__.py
COPY src/identity/privacy.py src/identity/privacy.py
COPY lab/__init__.py lab/__init__.py
COPY lab/console lab/console
# Only privacy.py is needed from src.identity; an empty package init keeps
# the embedder / gallery dependencies (opencv, torch) out of the image.
RUN echo "" > src/identity/__init__.py && mkdir -p /data
ENV ARGUS_LAB_DB=/data/console.db PYTHONUNBUFFERED=1
EXPOSE 8150
CMD ["uvicorn", "--factory", "lab.console.app:create_app", "--host", "0.0.0.0", "--port", "8150"]
