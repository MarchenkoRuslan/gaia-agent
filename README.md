---
title: GAIA Final Assignment Agent
emoji: 🕵️
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: false
---

# GAIA agent — Hugging Face Agents Course, Unit 4

An agent for the [Unit 4 final assignment](https://huggingface.co/learn/agents-course/unit4/introduction):
20 level-1 questions from the [GAIA benchmark](https://huggingface.co/papers/2311.12983), scored by exact match
(30% needed for the certificate).

## How it works

- **Agent:** [smolagents](https://github.com/huggingface/smolagents) `CodeAgent` (the model writes and runs Python).
- **LLM:** Google Gemini via the free tier of the Gemini API (OpenAI-compatible endpoint).
  Free-tier quotas are tiny (≈20 requests/day per model) and models are often overloaded, so
  [`gemini_pool.py`](gemini_pool.py) rotates through a pool of models: a model that hits its daily quota is skipped,
  an overloaded one is retried and then replaced by the next one.
- **Tools** ([`tools.py`](tools.py)):
  | Tool | Purpose |
  |---|---|
  | `web_search` | DuckDuckGo meta-search (`ddgs`, Bing/Yahoo backends) |
  | `visit_webpage` | HTML/PDF → markdown, paginated, with `find=` to jump to key terms |
  | `wikipedia_search`, `wikipedia_page` | MediaWiki API, any language, any namespace, **historical revisions by date** |
  | `read_file` | xlsx/csv/pdf/docx/text |
  | `run_python_file` | executes an attached Python file |
  | `analyze_image`, `analyze_audio`, `analyze_youtube_video` | Gemini multimodal (vision, audio, YouTube URLs) |
  | `youtube_transcript` | captions with timestamps |
- **Answer formatting:** GAIA-style instructions plus `normalize_answer()` in [`agent.py`](agent.py)
  (strips `FINAL ANSWER:`, quotes, trailing periods, thousands separators; normalizes list separators;
  unwraps `final_answer("...")`). A `final_answer` check rejects explanation-like answers so the agent retries,
  and if the agent still ends with an explanation (e.g. after `max_steps`), one extra model call extracts the bare answer.
  Code fenced with ```` ``` ```` instead of `<code>` tags is converted so smolagents can parse it.
- **Attachments:** downloaded from the course API; if it has no file for a task, from the gated
  [`gaia-benchmark/GAIA`](https://huggingface.co/datasets/gaia-benchmark/GAIA) dataset (needs `HF_TOKEN`).

## Files

| File | |
|---|---|
| `app.py` | Gradio app for the Space: run the agent (answers are cached), submit cached answers |
| `agent.py` | `GaiaAgent`: model, prompt, answer normalization |
| `tools.py` | Agent tools |
| `gemini_pool.py` | Free-tier model rotation |
| `gaia_api.py` | Course API client (questions, files, submit) |
| `run_local.py` | Local runner: caching, traces, scoring against GAIA validation, submission |

## Running locally

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Windows; use .venv/bin/pip on Linux/macOS
cp .env.example .env                             # set GEMINI_API_KEY (https://aistudio.google.com/apikey) and HF_TOKEN
python run_local.py --workers 3                  # answers are cached in cache/answers.json, traces in cache/traces/
python run_local.py --only 8e867cd7              # (re)run one task by id prefix
python run_local.py --score                      # score cached answers against GAIA validation
python run_local.py --submit                     # submit cached answers to the course leaderboard
python app.py                                    # Gradio UI
```

Local scoring uses the gated GAIA validation metadata: accept the dataset terms on Hugging Face and set `HF_TOKEN`;
`run_local.py` downloads it into `gaia_validation/` (not committed). Ground-truth answers are only used for local
evaluation, never by the agent.

## Space setup

Hosting Gradio Spaces on free CPU now requires a PRO subscription, so the
[Space](https://huggingface.co/spaces/Movetoon/Final_Assignment_Agent) is a free **static** Space that only
publishes the code (`index.html` is its landing page). The agent is run locally and the answers are submitted with
`python run_local.py --submit`, using the Space code link as `agent_code`.

To run the Gradio app in a Space instead (PRO), change the frontmatter above to `sdk: gradio`,
`sdk_version: 6.33.0`, `python_version: "3.12"`, `app_file: app.py`, `hf_oauth: true`, and add the secrets
`GEMINI_API_KEY` and `HF_TOKEN` (read access, GAIA terms accepted). Optional variables:
`GEMINI_MODELS` (comma-separated model pool), `GAIA_WORKERS` (parallel questions, default 2).
