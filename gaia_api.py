"""Client for the course scoring API (questions, attached files, submission)."""

import os
from pathlib import Path

import requests

API_URL = "https://agents-course-unit4-scoring.hf.space"
GAIA_DATASET = "gaia-benchmark/GAIA"
GAIA_FILES_DIR = "2023/validation"


def fetch_questions() -> list[dict]:
    resp = requests.get(f"{API_URL}/questions", timeout=30)
    resp.raise_for_status()
    return resp.json()


def _download_from_gaia_dataset(file_name: str, dest: Path) -> bool:
    """Fallback: the attachments are the original GAIA validation files (gated dataset, needs HF_TOKEN)."""
    token = os.getenv("HF_TOKEN")
    if not token:
        return False
    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(GAIA_DATASET, f"{GAIA_FILES_DIR}/{file_name}", repo_type="dataset", token=token)
        dest.write_bytes(Path(cached).read_bytes())
        return True
    except Exception as e:
        print(f"GAIA dataset download failed for {file_name}: {e}")
        return False


def download_task_file(task_id: str, file_name: str, dest_dir: str | Path) -> str | None:
    """Downloads the file attached to a task (if any) and returns its local path."""
    if not file_name:
        return None
    dest = Path(dest_dir) / file_name
    if dest.exists() and dest.stat().st_size > 0:
        return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = requests.get(f"{API_URL}/files/{task_id}", timeout=60)
        if resp.status_code == 200 and resp.content:
            dest.write_bytes(resp.content)
            return str(dest)
        print(f"Course API has no file for task {task_id} (HTTP {resp.status_code}), trying the GAIA dataset")
    except requests.RequestException as e:
        print(f"Course API file download failed for {task_id}: {e}, trying the GAIA dataset")
    return str(dest) if _download_from_gaia_dataset(file_name, dest) else None


def submit_answers(username: str, agent_code: str, answers: list[dict]) -> dict:
    payload = {"username": username.strip(), "agent_code": agent_code, "answers": answers}
    resp = requests.post(f"{API_URL}/submit", json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()
