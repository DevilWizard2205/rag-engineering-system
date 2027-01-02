"""Run the offline API and evaluation suite without collecting live demos."""

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
# Some older test_*.py files execute live integrations at import time.
MODULES = (
    "api_health",
    "settings",
    "api_runtime",
    "api_ask",
    "api_ingest",
    "api_documents",
    "api_security",
    "citation_markers",
    "evidence_verifier",
    "attribution",
    "verification_guard",
    "holdout",
    "day8",
    "day8_replay",
    "day8_probe",
    "day8_answerability",
    "citation_repair",
    "compare_repair",
    "repair_mapping",
)


def main() -> int:
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("RAG_", "PYTEST_"))}
    env.update(
        ANONYMIZED_TELEMETRY="False",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OPENAI_API_KEY="",
        NVIDIA_API_KEY="",
    )
    files = [f"tests/test_{name}.py" for name in MODULES]
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *files],
        cwd=ROOT,
        env=env,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
