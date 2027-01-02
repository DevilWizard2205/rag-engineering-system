"""Build and test with Docker Desktop or Engine. Uses only the Python stdlib."""

import argparse
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import uuid


ROOT = Path(__file__).resolve().parents[1]


def check(preflight: bool) -> None:
    docker = shutil.which("docker")
    if not docker:
        raise RuntimeError("Docker CLI missing. Install Docker Desktop and reopen PowerShell.")

    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("COMPOSE_", "RAG_", "NVIDIA_", "OPENAI_"))}
    env.update(
        API_PORT="0", NVIDIA_API_KEY="", DOCKER_BUILDKIT="1",
        RAG_API_KEY=secrets.token_urlsafe(32), RAG_RATE_LIMIT_PER_MINUTE="5",
    )
    project = "ragcheck-" + uuid.uuid4().hex[:12]
    test_image = f"{project}:tests"

    def run(*args, **kwargs):
        return subprocess.run(
            [docker, *args], cwd=ROOT, env=env, text=True, check=True, **kwargs
        )

    try:
        platform = run("info", "--format", "{{.OSType}}/{{.Architecture}}",
                       stdout=subprocess.PIPE, timeout=30).stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("Start Docker Desktop with its Linux engine, then retry.") from exc
    print(f"Docker engine: {platform}", flush=True)
    if platform not in {"linux/amd64", "linux/x86_64"}:
        raise RuntimeError("These CPU constraints target a Linux x86-64 engine.")
    run("compose", "version")

    with tempfile.TemporaryDirectory() as tmp:
        # Never interpolate the developer's .env or reuse their Compose project.
        blank = Path(tmp) / "empty.env"
        blank.touch()
        compose = ("compose", "--env-file", str(blank), "--project-name", project,
                   "-f", str(ROOT / "compose.yaml"))
        run(*compose, "config", "--quiet")
        print("Docker preflight passed.", flush=True)
        if preflight:
            return

        run("build", "--target", "tests", "--tag", test_image, ".")
        try:
            run("run", "--rm", "--network", "none", test_image)
        finally:
            run("image", "rm", test_image)

        run(*compose, "build", "api")
        probe = (ROOT / "scripts" / "docker_probe.py").read_text(encoding="utf-8")
        try:
            for phase in ("seed", "verify"):
                run(*compose, "up", "--detach", "--no-build", "--pull", "never",
                    "--force-recreate", "--wait", "--wait-timeout", "180", "api")
                run(*compose, "exec", "-T", "-e", "HF_HUB_OFFLINE=1",
                    "api", "python", "-", phase, project, input=probe, timeout=180)
        finally:
            # The project name is generated above. Only its test volumes are removed.
            run(*compose, "down", "--volumes")
        print("Docker checks passed. Local image: rag-engineering-system:local")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true",
                        help="Check Docker and Compose without building or downloading")
    try:
        check(parser.parse_args().preflight)
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"Docker check stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
