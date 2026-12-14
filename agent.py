"""GAIA agent: smolagents CodeAgent on top of Google Gemini (free tier) with web, Wikipedia, file and media tools."""

import os
import re
from pathlib import Path

from smolagents import CodeAgent, LogLevel, OpenAIModel

import gemini_pool
from tools import ALL_TOOLS

GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"

INSTRUCTIONS = """You are a general AI assistant solving questions from the GAIA benchmark.
Investigate with your tools step by step and verify facts in primary sources (Wikipedia, official sites, papers) instead of answering from memory.

How to work:
- Be efficient: every step costs a model request. When tool calls are independent, make several of them in the same code block, and print only the relevant parts of long outputs.
- Attached file: its local path is given in the task. Use read_file for spreadsheets/documents/code, analyze_image for images, analyze_audio for audio, run_python_file to execute attached Python. For spreadsheet calculations load the data with pandas (pd.read_excel(path)) in code and compute exactly.
- YouTube links: use analyze_youtube_video (it watches frames and listens to audio); youtube_transcript gives spoken words with timestamps.
- Wikipedia: wikipedia_search, then wikipedia_page. If the question refers to a point in time ("as of July 2023", "the 2022 version"), pass date= to read the revision from that time. Use lang= for other language editions (e.g. 'pl', 'ja'). Wikipedia project pages (featured article logs, nomination archives) can also be read with wikipedia_page.
- Web: web_search, then visit_webpage on the most promising results; use find= to locate key terms in long pages and follow links to primary sources (e.g. the paper PDF). If a site blocks you, try web.archive.org or another source.
- Logic, puzzles and data: solve them with Python code rather than in your head. Text may be written backwards or encoded: decode it first.
- Counts and lists: enumerate the items explicitly from the source before counting; check inclusion criteria (dates inclusive, category definitions).
- Before answering, re-read the question and make sure the answer has exactly the requested form (unit, rounding, order, first/last name only, code, singular/plural, language/script).

Final answer rules (the answer is scored by exact match):
- Call final_answer with a string containing ONLY the answer: no explanation, no 'FINAL ANSWER' prefix, no trailing period.
- Number: write digits without thousands separators and without units or symbols such as $ or % unless the question asks for them; apply requested rounding/decimals.
- String: as few words as possible, no articles, no abbreviations (e.g. write full city names), write digits in plain text unless specified otherwise.
- List: comma separated (", " between items), apply the rules above to every element and follow the requested ordering.
"""

_PREFIX_RE = re.compile(r"^\s*(?:\*\*)?\s*(?:final\s+answer|answer)\s*(?:\*\*)?\s*[:：-]\s*", re.IGNORECASE)
_THOUSANDS_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")


def normalize_answer(answer) -> str:
    """Cleans the model output so that only the bare answer remains."""
    if answer is None:
        return ""
    text = str(answer).strip()
    text = _PREFIX_RE.sub("", text)
    text = text.replace("**", "").replace("`", "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    text = text.rstrip(".").strip()
    if _THOUSANDS_RE.match(text):
        return text.replace(",", "")
    if "," in text:
        text = ", ".join(part.strip() for part in text.split(","))
    return re.sub(r"\s+", " ", text)


def _check_final_answer(final_answer, memory, agent=None) -> bool:
    text = str(final_answer).strip()
    if not text:
        raise ValueError("The final answer is empty. Keep investigating and provide a concrete answer.")
    if len(text) > 300:
        raise ValueError(
            "The final answer is too long. Provide only the bare answer (a number, a few words or a short list)."
        )
    return True


class PooledGeminiModel(OpenAIModel):
    """OpenAIModel over Gemini's OpenAI-compatible endpoint that rotates through the free-tier model pool."""

    def __init__(self, **kwargs):
        pool = gemini_pool.available_models() or gemini_pool.model_pool()
        # retry=False: quota/overload handling is done by gemini_pool instead of smolagents' 60s backoff
        super().__init__(model_id=pool[0], retry=False, **kwargs)

    def generate(self, *args, **kwargs):
        def attempt(model_id: str):
            self.model_id = model_id
            return super(PooledGeminiModel, self).generate(*args, **kwargs)

        return gemini_pool.call_with_pool(attempt)


def build_model() -> OpenAIModel:
    rpm = os.getenv("GEMINI_RPM")
    return PooledGeminiModel(
        api_base=GEMINI_OPENAI_BASE,
        api_key=os.environ["GEMINI_API_KEY"],
        client_kwargs={"timeout": 240, "max_retries": 0},
        requests_per_minute=float(rpm) if rpm else None,
    )


class GaiaAgent:
    def __init__(self, max_steps: int = 12, verbosity: int = 1):
        self.model = build_model()
        self.max_steps = max_steps
        self.verbosity = verbosity

    def _new_agent(self) -> CodeAgent:
        return CodeAgent(
            tools=ALL_TOOLS,
            model=self.model,
            instructions=INSTRUCTIONS,
            max_steps=self.max_steps,
            additional_authorized_imports=[
                "pandas", "numpy", "openpyxl", "re", "json", "math", "statistics", "datetime",
                "collections", "itertools", "unicodedata", "fractions", "decimal", "string", "csv",
            ],
            final_answer_checks=[_check_final_answer],
            verbosity_level=LogLevel(self.verbosity),
        )

    def __call__(self, question: str, file_path: str | None = None, file_name: str | None = None) -> str:
        answer, _ = self.run(question, file_path, file_name)
        return answer

    def run(self, question: str, file_path: str | None = None, file_name: str | None = None) -> tuple[str, CodeAgent]:
        """Returns the normalized answer and the agent (whose memory holds the trace)."""
        task = question
        if file_path:
            path = Path(file_path).resolve()
            task += (
                f"\n\nAttached file (the file the question refers to): {path}\n"
                f"File type: {path.suffix.lower() or 'unknown'}"
            )
        elif file_name:
            task += f"\n\nNote: the attached file '{file_name}' could not be downloaded; it is not available to you."
        agent = self._new_agent()
        raw = agent.run(task)
        return normalize_answer(raw), agent
