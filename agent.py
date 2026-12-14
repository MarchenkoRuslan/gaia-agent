"""GAIA agent: smolagents CodeAgent on top of Google Gemini (free tier) with web, Wikipedia, file and media tools."""

import os
import re
from pathlib import Path

from smolagents import CodeAgent, LogLevel, OpenAIModel
from smolagents.models import ChatMessage, MessageRole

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
- Items taken from a source (ingredients, names, titles): copy each one verbatim with all its qualifiers (e.g. 'freshly ground black pepper', not 'black pepper'); drop only quantities and units.
- Before answering, re-read the question and make sure the answer has exactly the requested form (unit, rounding, order, first/last name only, code, singular/plural, language/script).

Final answer rules (the answer is scored by exact match):
- Call final_answer with a string containing ONLY the answer: no explanation, no 'FINAL ANSWER' prefix, no trailing period.
- Number: write digits without thousands separators and without units or symbols such as $ or % unless the question asks for them; apply requested rounding/decimals.
- String: as few words as possible, no articles, no abbreviations (e.g. write full city names), write digits in plain text unless specified otherwise.
- List: comma separated (", " between items), apply the rules above to every element and follow the requested ordering.
"""

BARE_ANSWER_RULES = (
    "Reply with ONLY the bare final answer: a number, as few words as possible, or a comma separated list. "
    "No explanation, no code, no 'Answer:' prefix, no trailing period."
)

_PREFIX_RE = re.compile(r"^\s*(?:\*\*)?\s*(?:final\s+answer|answer)\s*(?:\*\*)?\s*[:：-]\s*", re.IGNORECASE)
_THOUSANDS_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_FINAL_ANSWER_CALL_RE = re.compile(r"final_answer\(\s*(?P<q>\"\"\"|'''|\"|')(?P<value>.*?)(?P=q)\s*\)", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:python|py|py3)?[ \t]*\n(.*?)\n?```(?:\s*</code>)?", re.DOTALL | re.IGNORECASE)
_SENTENCE_RE = re.compile(r"[a-z0-9)\]*]\.\s+[A-Z(*]")
_EXPLANATION_START_RE = re.compile(
    r"^(?:to (?:find|determine|answer)|the answer|based on|according to|after |i |we |here )", re.IGNORECASE
)


def fix_code_tags(text: str) -> str:
    """Gemini sometimes wraps code in ``` fences instead of <code> tags; convert so smolagents can parse it."""
    if "<code>" in text or "```" not in text:
        return text
    return _FENCE_RE.sub(lambda m: f"<code>\n{m.group(1)}\n</code>", text)


def looks_like_explanation(text: str) -> bool:
    text = text.strip()
    if "\n" in text or len(text) > 200 or _FINAL_ANSWER_CALL_RE.search(text):
        return True
    if len(text) > 60 and _SENTENCE_RE.search(text):
        return True
    return len(text) > 40 and bool(_EXPLANATION_START_RE.match(text))


def normalize_answer(answer) -> str:
    """Cleans the model output so that only the bare answer remains."""
    if answer is None:
        return ""
    text = str(answer).strip()
    calls = list(_FINAL_ANSWER_CALL_RE.finditer(text))
    if calls:
        text = calls[-1].group("value").strip()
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
    if looks_like_explanation(text):
        raise ValueError(
            "The final answer looks like an explanation. Call final_answer again with only the bare answer "
            "(a number, a few words or a short comma separated list)."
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

        message = gemini_pool.call_with_pool(attempt)
        if isinstance(message.content, str):
            message.content = fix_code_tags(message.content)
        return message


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
        agent = CodeAgent(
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
        # Used when max_steps is reached: smolagents' default prompt asks for "an answer" with no format rules.
        agent.prompt_templates["final_answer"]["post_messages"] += "\n\n" + BARE_ANSWER_RULES
        return agent

    def _extract_bare_answer(self, question: str, text: str) -> str:
        """Second chance when the agent returned an explanation instead of a bare answer."""
        prompt = (
            f"Question:\n{question}\n\nA research assistant produced this response:\n{text}\n\n"
            f"Extract the final answer to the question from the response. {BARE_ANSWER_RULES}"
        )
        try:
            message = self.model.generate(
                [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": prompt}])]
            )
            extracted = normalize_answer(message.content)
        except Exception:
            extracted = ""
        if extracted and not looks_like_explanation(extracted):
            return extracted
        tail = re.split(r"(?i)\banswer\s*(?:is)?\s*[:：]", text)[-1]
        return normalize_answer(tail.strip().splitlines()[-1] if tail.strip() else text)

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
        answer = normalize_answer(agent.run(task))
        if looks_like_explanation(answer):
            answer = self._extract_bare_answer(question, answer)
        return answer, agent
