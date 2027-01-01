# Run the RAG API with Docker

Use Docker Desktop in Linux container mode on an x86-64 PC, or a local Linux x86-64 Docker Engine with Compose v2 and BuildKit. Start the engine first. Run the commands below in PowerShell from the repository root.

The API allows uploads and deletion without authentication. Keep it on loopback, use trusted files and leave it off public networks.

## 1. Check the installation

The checker uses the Python standard library. This first command downloads nothing.

```powershell
python -m scripts.check_docker --preflight
```

Look for `Docker preflight passed.` If the CLI is missing, install [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/) and reopen PowerShell. If the engine cannot be reached, open Docker Desktop and wait for the Linux engine to finish starting.

## 2. Test with disposable storage

```powershell
python -m scripts.check_docker
```

The first build downloads the base image and Python packages, including a roughly 196 MB CPU PyTorch wheel. BuildKit caches dependencies for later runs. The test container runs the offline suite with networking disabled. The checker then builds the API image, starts a temporary Compose project with an empty environment file and no provider key, and checks the following behavior.

- The API runs as a non-root user. Health returns 200 and readiness reports `missing_api_key`.
- A blank question returns 422 and a valid question returns 503. Both responses have a trace ID.
- The CPU libraries load. The checker writes a synthetic vector to a fresh Chroma collection and a marker to the model cache.
- After the container is replaced, the API can still list and inspect that document. The cache marker also survives.

The checker removes its disposable project and volumes and keeps `rag-engineering-system:local`. It leaves the normal Compose volumes and host indexes alone. It skips model weights, live ingestion and NVIDIA calls. Step 4 covers the live path.

## 3. Start your local API

If you have a project `.env`, Compose picks up its configured settings. To create one, copy the example only if you need it.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up --detach --wait --wait-timeout 600 --pull never --no-build
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health
Start-Process http://127.0.0.1:8000/docs
```

If you skipped the checker, run `docker compose build api` first. If port 8000 is occupied by your host Uvicorn server, stop it with Ctrl+C or set `$env:API_PORT = "8001"` before starting Compose and use 8001 in the URLs.

The image health check uses `/health`. Check `/ready` separately in Swagger. A fresh server can be healthy while returning 503 for queries.

| Readiness | What to do |
| --- | --- |
| `missing_api_key` | Add `NVIDIA_API_KEY` to your local `.env` if you want generation, then run `docker compose up -d --force-recreate --wait --wait-timeout 600`. |
| `empty_index` | Upload a document. The Docker index starts separately from your Windows index. |
| `initialization_failed` | Inspect `docker compose logs --tail 60 api` and check storage and model downloads. |
| `ready` | The local query pipeline has initialized. The provider key is first exercised during a live query. |

The image excludes the real `.env`, data, evaluation outputs and virtual environment. Compose passes the NVIDIA key to the running service. Anyone with Docker access can inspect that environment. Keep the key private and avoid sharing unredacted Compose configuration or inspection output.

## 4. Try the live path

In [Swagger](http://127.0.0.1:8000/docs), use `POST /v1/ingest` with a small, non-sensitive text file. The first upload can download model weights. Use `GET /v1/documents` to record the document ID. With a key and a ready pipeline, send a question about the file to `POST /v1/ask` and inspect its citations. Questions and matching passages can go to NVIDIA.

To verify local persistence, run the following and look for the same ID.

```powershell
docker compose down
docker compose up -d --wait --wait-timeout 600 --pull never --no-build
Invoke-RestMethod http://127.0.0.1:8000/v1/documents | ConvertTo-Json -Depth 5
```

Stop with `docker compose down`. **Adding `-v` deletes this project's index and cached models.** The `index` volume holds `/var/lib/rag/chroma` and `models` holds `/home/rag/.cache`. Compose deliberately fixes the storage path inside the container and ignores the host's `RAG_CHROMA_DIR`. Keep one worker and one replica because the write lock and BM25 index live in one process.

## Automation

- **RAG checks** runs on pull requests, pushes to `main` and manual dispatch. It uses the same disposable check as step 2, with read-only repository access and no NVIDIA key.
- **Publish verified API image** is manual. To publish, choose the workflow under Actions and run it on `main`. It repeats the checks and pushes the resulting image to GitHub Container Registry under `ghcr.io/<owner>/<repository>:sha-<full-commit>`. It needs package write permission. Normal pushes do not publish an image. Hosting the API is a separate step.

## Dependency updates

The root `requirements.txt` still installs the app and pytest for local development. The API image uses `requirements/runtime.txt` and excludes pytest and the evaluation fixtures. Both Docker targets use the same Linux CPU constraints.

To update the constraints, use a fresh Linux x86-64 Python 3.12 environment. Install the chosen CPU torch wheel from the PyTorch CPU index with `--no-deps`, then install `torch` and `-r requirements.txt` from PyPI as in the Dockerfile, omitting the old constraints during resolution. Run `python -m pip check`, review `python -m pip freeze` for unexpected packages, and update `requirements/linux-cpu.txt`. Run the full checker before committing. The pins cover Python package versions. Debian updates and downloaded model revisions can still change.
