"""Run the agent locally on the course questions, cache answers, compare with GAIA validation and optionally submit.

Examples:
    python run_local.py                      # answer every question not yet cached
    python run_local.py --only 8e867cd7 cca5  # (re)run selected tasks by id prefix
    python run_local.py --rerun-wrong         # rerun tasks that are wrong against the validation set
    python run_local.py --score               # only print the score of cached answers
    python run_local.py --submit              # submit cached answers to the leaderboard
"""

import argparse
import json
import os
import re
import string
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from gaia_api import download_task_file, fetch_questions, submit_answers  # noqa: E402

ROOT = Path(__file__).parent
CACHE = ROOT / "cache"
ANSWERS_FILE = CACHE / "answers.json"
TRACES = CACHE / "traces"
DOWNLOADS = ROOT / "downloads"
GAIA_META = ROOT / "gaia_validation" / "2023" / "validation" / "metadata.parquet"
SPACE_ID = os.getenv("SPACE_ID", "Movetoon/Final_Assignment_Agent")
USERNAME = os.getenv("HF_USERNAME", "Movetoon")

_lock = threading.Lock()


# ---------------------------------------------------------------- GAIA scorer (official logic)

def _norm_num(s: str) -> float:
    for ch in ["$", "%", ","]:
        s = s.replace(ch, "")
    try:
        return float(s)
    except ValueError:
        return float("inf")


def _norm_str(s: str, remove_punct: bool = True) -> str:
    s = re.sub(r"\s", "", s).lower()
    return s.translate(str.maketrans("", "", string.punctuation)) if remove_punct else s


def _is_float(x: str) -> bool:
    try:
        float(x)
        return True
    except ValueError:
        return False


def gaia_score(answer: str, truth: str) -> bool:
    answer, truth = str(answer), str(truth)
    if _is_float(truth):
        return _norm_num(answer) == float(truth)
    if any(c in truth for c in ",;"):
        gt, ma = re.split(r"[,;]", truth), re.split(r"[,;]", answer)
        if len(gt) != len(ma):
            return False
        return all(
            _norm_num(m) == float(g) if _is_float(g) else _norm_str(m, False) == _norm_str(g, False)
            for m, g in zip(ma, gt)
        )
    return _norm_str(answer) == _norm_str(truth)


def exact_score(answer: str, truth: str) -> bool:
    return str(answer).strip().lower() == str(truth).strip().lower()


def load_truth() -> dict[str, str]:
    if not GAIA_META.exists() and os.getenv("HF_TOKEN"):
        try:
            from huggingface_hub import hf_hub_download

            hf_hub_download("gaia-benchmark/GAIA", "2023/validation/metadata.parquet", repo_type="dataset",
                            token=os.environ["HF_TOKEN"], local_dir=ROOT / "gaia_validation")
        except Exception as e:
            print(f"GAIA validation metadata unavailable ({e}); scoring disabled")
    if not GAIA_META.exists():
        return {}
    import pandas as pd

    df = pd.read_parquet(GAIA_META)
    return dict(zip(df["task_id"], df["Final answer"]))


# ---------------------------------------------------------------- cache & traces

def load_answers() -> dict:
    if ANSWERS_FILE.exists():
        return json.loads(ANSWERS_FILE.read_text(encoding="utf8"))
    return {}


def save_answer(task_id: str, record: dict) -> None:
    with _lock:
        data = load_answers()
        data[task_id] = record
        CACHE.mkdir(exist_ok=True)
        ANSWERS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")


def write_trace(task_id: str, question: str, agent, answer: str, error: str | None = None) -> None:
    TRACES.mkdir(parents=True, exist_ok=True)
    lines = [f"# {task_id}", "", "## Question", question, ""]
    if agent is not None:
        for step in agent.memory.steps:
            num = getattr(step, "step_number", None)
            if num is None:
                continue
            lines.append(f"## Step {num}")
            if getattr(step, "model_output", None):
                lines += ["### Model output", str(step.model_output), ""]
            if getattr(step, "observations", None):
                lines += ["### Observations", str(step.observations)[:6000], ""]
            if getattr(step, "error", None):
                lines += ["### Error", str(step.error), ""]
    if error:
        lines += ["## Exception", error]
    lines += ["## Final answer", answer]
    (TRACES / f"{task_id}.md").write_text("\n".join(lines), encoding="utf8")


# ---------------------------------------------------------------- main

def solve(agent_factory, q: dict) -> None:
    task_id, question = q["task_id"], q["question"]
    file_path = download_task_file(task_id, q.get("file_name", ""), DOWNLOADS)
    started = time.time()
    agent, error = None, None
    try:
        answer, agent = agent_factory().run(question, file_path, q.get("file_name"))
    except Exception:
        error = traceback.format_exc()
        answer = ""
    elapsed = round(time.time() - started)
    write_trace(task_id, question, agent, answer, error)
    save_answer(task_id, {"question": question, "answer": answer, "seconds": elapsed, "error": bool(error)})
    print(f"[done] {task_id[:8]} in {elapsed}s -> {answer!r}" + (" (ERROR)" if error else ""), flush=True)


def report(questions: list[dict], show_expected: bool) -> None:
    answers, truth = load_answers(), load_truth()
    n_gaia = n_exact = 0
    print()
    for q in questions:
        tid = q["task_id"]
        ans = answers.get(tid, {}).get("answer")
        if ans is None:
            mark = "  -  "
        elif truth:
            g, e = gaia_score(ans, truth[tid]), exact_score(ans, truth[tid])
            n_gaia += g
            n_exact += e
            mark = "OK   " if e else ("~OK  " if g else "FAIL ")
        else:
            mark = "?    "
        line = f"{mark} {tid[:8]}  {q['question'][:60]!r:64}  -> {ans!r}"
        if show_expected and truth and ans is not None and not gaia_score(ans, truth[tid]):
            line += f"   [expected: {truth[tid]!r}]"
        print(line)
    if truth:
        total = len(questions)
        print(f"\nExact match: {n_exact}/{total} ({100 * n_exact / total:.0f}%)   GAIA scorer: {n_gaia}/{total}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="task_id prefixes to (re)run")
    parser.add_argument("--rerun-wrong", action="store_true", help="rerun tasks that fail against GAIA validation")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--models", default=None, help="comma separated Gemini model pool (overrides GEMINI_MODELS)")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--score", action="store_true", help="only print the score of cached answers")
    parser.add_argument("--show-expected", action="store_true", help="show expected answers for wrong tasks")
    parser.add_argument("--submit", action="store_true", help="submit cached answers")
    args = parser.parse_args()

    questions = fetch_questions()

    if args.submit:
        answers = load_answers()
        payload = [{"task_id": q["task_id"], "submitted_answer": answers[q["task_id"]]["answer"]}
                   for q in questions if q["task_id"] in answers]
        result = submit_answers(USERNAME, f"https://huggingface.co/spaces/{SPACE_ID}/tree/main", payload)
        print(json.dumps(result, indent=2))
        return

    if not args.score:
        from agent import GaiaAgent
        import gemini_pool

        if args.models:
            os.environ["GEMINI_MODELS"] = args.models
        cached, truth = load_answers(), load_truth()
        if args.only:
            todo = [q for q in questions if any(q["task_id"].startswith(p) for p in args.only)]
        elif args.rerun_wrong:
            todo = [q for q in questions
                    if q["task_id"] not in cached or not gaia_score(cached[q["task_id"]]["answer"], truth[q["task_id"]])]
        else:
            todo = [q for q in questions if q["task_id"] not in cached or cached[q["task_id"]].get("error")]
        print(f"Running {len(todo)} task(s) with {args.workers} worker(s)...")
        verbosity = 1 if args.workers == 1 else 0

        def factory():
            return GaiaAgent(max_steps=args.max_steps, verbosity=verbosity)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(lambda q: solve(factory, q), todo))
        print(f"\nModel requests this run: {dict(gemini_pool.usage)}")

    report(questions, args.show_expected)


if __name__ == "__main__":
    main()
