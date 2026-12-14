"""Gradio app for the Hugging Face Agents Course Unit 4 final assignment (GAIA subset)."""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import gradio as gr
import pandas as pd
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

from agent import GaiaAgent  # noqa: E402
from gaia_api import download_task_file, fetch_questions, submit_answers  # noqa: E402

WORK_DIR = Path(os.getenv("GAIA_WORK_DIR", "/tmp/gaia" if os.name != "nt" else "cache_app"))
ANSWERS_FILE = WORK_DIR / "answers.json"
WORKERS = int(os.getenv("GAIA_WORKERS", "2"))

_lock = threading.Lock()


def _load_answers() -> dict:
    if ANSWERS_FILE.exists():
        return json.loads(ANSWERS_FILE.read_text(encoding="utf8"))
    return {}


def _save_answer(task_id: str, question: str, answer: str) -> None:
    with _lock:
        data = _load_answers()
        data[task_id] = {"question": question, "answer": answer}
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        ANSWERS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")


def _table(questions: list[dict]) -> pd.DataFrame:
    answers = _load_answers()
    return pd.DataFrame(
        [
            {"Task ID": q["task_id"], "Question": q["question"], "Submitted Answer": answers.get(q["task_id"], {}).get("answer", "")}
            for q in questions
        ]
    )


def _solve(q: dict) -> str:
    file_path = download_task_file(q["task_id"], q.get("file_name", ""), WORK_DIR / "files")
    try:
        answer = GaiaAgent(verbosity=1)(q["question"], file_path, q.get("file_name"))
    except Exception as e:
        print(f"Agent error on {q['task_id']}: {e}")
        answer = ""
    _save_answer(q["task_id"], q["question"], answer)
    return answer


def run_agent(rerun_all: bool):
    """Answers all questions (skipping cached ones unless rerun_all) and streams progress."""
    if not os.getenv("GEMINI_API_KEY"):
        yield "GEMINI_API_KEY is not set (add it in the Space settings -> Secrets).", None
        return
    try:
        questions = fetch_questions()
    except Exception as e:
        yield f"Error fetching questions: {e}", None
        return
    cached = _load_answers()
    todo = [q for q in questions if rerun_all or not cached.get(q["task_id"], {}).get("answer")]
    yield f"Fetched {len(questions)} questions, running agent on {len(todo)} ({WORKERS} in parallel)...", _table(questions)
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(_solve, q): q for q in todo}
        for future in as_completed(futures):
            done += 1
            q = futures[future]
            yield f"Answered {done}/{len(todo)} (last: {q['task_id'][:8]} -> {future.result()!r})", _table(questions)
    yield f"Finished: {len(_load_answers())}/{len(questions)} answers cached. Now press 'Submit cached answers'.", _table(questions)


def submit(profile: gr.OAuthProfile | None):
    if not profile:
        return "Please log in to Hugging Face with the button above first.", None
    space_id = os.getenv("SPACE_ID", "Movetoon/Final_Assignment_Agent")
    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"
    try:
        questions = fetch_questions()
    except Exception as e:
        return f"Error fetching questions: {e}", None
    answers = _load_answers()
    payload = [
        {"task_id": q["task_id"], "submitted_answer": answers[q["task_id"]]["answer"]}
        for q in questions
        if q["task_id"] in answers
    ]
    if not payload:
        return "No cached answers. Run the agent first.", _table(questions)
    try:
        result = submit_answers(profile.username, agent_code, payload)
    except Exception as e:
        return f"Submission failed: {e}", _table(questions)
    status = (
        f"Submission successful!\nUser: {result.get('username')}\n"
        f"Overall score: {result.get('score', 'N/A')}% "
        f"({result.get('correct_count', '?')}/{result.get('total_attempted', '?')} correct)\n"
        f"Message: {result.get('message', '')}"
    )
    return status, _table(questions)


def run_and_submit(rerun_all: bool, profile: gr.OAuthProfile | None):
    if not profile:
        yield "Please log in to Hugging Face with the button above first.", None
        return
    for status, table in run_agent(rerun_all):
        yield status, table
    yield submit(profile)


with gr.Blocks(title="GAIA Agent") as demo:
    gr.Markdown(
        """
        # GAIA Agent — Agents Course Unit 4

        smolagents `CodeAgent` + Google Gemini with web search, Wikipedia (incl. historical revisions),
        web/PDF reader, file readers, Python execution, and Gemini vision/audio/YouTube understanding.

        1. Log in with Hugging Face.
        2. **Run agent** answers all questions and caches the answers (takes a while; progress is shown below).
        3. **Submit cached answers** sends them for scoring. Or use **Run & submit** to do both.
        """
    )
    gr.LoginButton()
    rerun = gr.Checkbox(label="Re-run questions that already have a cached answer", value=False)
    with gr.Row():
        run_btn = gr.Button("Run agent")
        submit_btn = gr.Button("Submit cached answers")
        both_btn = gr.Button("Run & submit", variant="primary")
    status_box = gr.Textbox(label="Status / submission result", lines=5, interactive=False)
    table = gr.DataFrame(label="Questions and agent answers", wrap=True)

    run_btn.click(run_agent, inputs=[rerun], outputs=[status_box, table])
    submit_btn.click(submit, outputs=[status_box, table])
    both_btn.click(run_and_submit, inputs=[rerun], outputs=[status_box, table])


if __name__ == "__main__":
    demo.launch(debug=True, share=False)
