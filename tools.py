"""Tools used by the GAIA agent: web, Wikipedia, files and Gemini-powered media understanding."""

import html
import os
import re
import subprocess
import sys
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from markdownify import markdownify
from smolagents import tool

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
WIKI_UA = "GAIA-course-agent/1.0 (https://huggingface.co/spaces/Movetoon/Final_Assignment_Agent)"
PAGE_CHARS = 20000
FIND_WINDOW = 700
MAX_FIND_HITS = 12


# ---------------------------------------------------------------- helpers

def _paginate(text: str, page: int, header: str) -> str:
    total = max(1, -(-len(text) // PAGE_CHARS))
    page = min(max(1, page), total)
    chunk = text[(page - 1) * PAGE_CHARS : page * PAGE_CHARS]
    more = f" Call again with page={page + 1} to read more." if page < total else ""
    return f"{header}\n[page {page}/{total}, {len(text)} chars total.{more}]\n\n{chunk}"


def _find(text: str, query: str, header: str) -> str:
    terms = [t.strip() for t in query.split("|") if t.strip()]
    hits: list[tuple[int, int]] = []
    for term in terms:
        for m in re.finditer(re.escape(term), text, flags=re.IGNORECASE):
            hits.append((max(0, m.start() - FIND_WINDOW), min(len(text), m.end() + FIND_WINDOW)))
    if not hits:
        return f"{header}\nNo matches for {terms!r}. Read the page with page=1 instead or try other terms."
    hits.sort()
    merged = [hits[0]]
    for start, end in hits[1:]:
        if start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    parts = [text[s:e] for s, e in merged[:MAX_FIND_HITS]]
    extra = f"\n({len(merged) - MAX_FIND_HITS} more matches omitted)" if len(merged) > MAX_FIND_HITS else ""
    return f"{header}\n{len(merged)} match region(s) for {terms!r}:\n\n" + "\n\n-----\n\n".join(parts) + extra


def _html_to_markdown(raw_html: str) -> str:
    soup = BeautifulSoup(raw_html, "html.parser")
    for sel in [
        "script", "style", "noscript", "svg", "iframe", "form",
        ".mw-editsection", "sup.reference", ".navbox", ".vertical-navbox", ".metadata",
        ".mw-jump-link", "#mw-navigation", "#footer", ".printfooter", ".catlinks",
    ]:
        for node in soup.select(sel):
            node.decompose()
    text = markdownify(str(soup), heading_style="ATX", strip=["img"])
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _pdf_to_text(data: bytes) -> str:
    from io import BytesIO

    from pypdf import PdfReader

    reader = PdfReader(BytesIO(data))
    return "\n\n".join(f"--- PDF page {i + 1} ---\n{p.extract_text() or ''}" for i, p in enumerate(reader.pages))


@lru_cache(maxsize=64)
def _fetch_url_text(url: str) -> str:
    headers = {"User-Agent": BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"}
    if "wikipedia.org" in url or "wikimedia.org" in url:
        headers["User-Agent"] = WIKI_UA
    resp = requests.get(url, headers=headers, timeout=40)
    resp.raise_for_status()
    ctype = resp.headers.get("content-type", "").lower()
    if "pdf" in ctype or resp.content[:5] == b"%PDF-":
        return _pdf_to_text(resp.content)
    if "html" in ctype or "<html" in resp.text[:2000].lower():
        return _html_to_markdown(resp.text)
    return resp.text


def _wiki_api(lang: str, params: dict) -> dict:
    params = {"format": "json", "formatversion": 2, **params}
    for attempt in range(4):
        resp = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php", params=params, headers={"User-Agent": WIKI_UA}, timeout=40
        )
        if resp.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()
    return {}


# ---------------------------------------------------------------- web

@tool
def web_search(query: str, max_results: int = 8) -> str:
    """Searches the web and returns the top results (title, URL and snippet).

    Args:
        query: The search query. Prefer specific queries with key names, dates and quoted phrases.
        max_results: Number of results to return (default 8).
    """
    from ddgs import DDGS

    last_error = None
    for attempt, backend in enumerate(["bing", "yahoo", "auto", "bing"]):
        try:
            raw = DDGS().text(query, max_results=max_results, backend=backend) or []
            # some engines return unusable relative redirect links (/go/v1/...)
            results = [r for r in raw if str(r.get("href", "")).startswith("http")]
            if results:
                return "\n\n".join(
                    f"[{i + 1}] {r.get('title', '')}\nURL: {r.get('href', '')}\n{r.get('body', '')}"
                    for i, r in enumerate(results)
                )
            last_error = "no results"
        except Exception as e:  # rate limits / transient network errors
            last_error = str(e)
        time.sleep(2 * (attempt + 1))
    return f"Search failed or returned nothing ({last_error}). Rephrase the query or use wikipedia_search."


@tool
def visit_webpage(url: str, page: int = 1, find: str = "") -> str:
    """Downloads a web page or PDF and returns its content as markdown text, paginated.

    Args:
        url: Full URL (http/https). Works for HTML pages and PDF files (e.g. arxiv.org/pdf/...).
        page: Page of the text to return (each page is ~20000 characters). Default 1.
        find: Optional search terms separated by '|'. If given, only text around case-insensitive matches is returned, which is the fastest way to locate facts in long pages.
    """
    try:
        text = _fetch_url_text(url)
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        return (
            f"HTTP error {code} for {url}. The site may block bots: try an archived copy "
            f"(https://web.archive.org/web/2023/{url}), another source, or search snippets."
        )
    except Exception as e:
        return f"Error fetching {url}: {e}"
    header = f"Content of {url}"
    return _find(text, find, header) if find.strip() else _paginate(text, page, header)


# ---------------------------------------------------------------- wikipedia

@tool
def wikipedia_search(query: str, lang: str = "en") -> str:
    """Searches Wikipedia and returns matching article titles with snippets.

    Args:
        query: Search terms.
        lang: Wikipedia language code, e.g. 'en', 'pl', 'ja', 'de'. Default 'en'.
    """
    try:
        data = _wiki_api(lang, {"action": "query", "list": "search", "srsearch": query, "srlimit": 10})
    except Exception as e:
        return f"Wikipedia search error: {e}"
    hits = data.get("query", {}).get("search", [])
    if not hits:
        return "No Wikipedia results. Try different keywords."
    return "\n".join(
        f"- {h['title']}: {html.unescape(re.sub(r'<[^>]+>', '', h.get('snippet', '')))}" for h in hits
    )


@tool
def wikipedia_page(title: str, lang: str = "en", date: str = "", page: int = 1, find: str = "") -> str:
    """Returns a Wikipedia page (any namespace, e.g. 'Wikipedia:Featured article candidates/...') as markdown, including tables.

    Args:
        title: Exact page title (use wikipedia_search to find it).
        lang: Wikipedia language code, e.g. 'en', 'pl', 'ja'. Default 'en'.
        date: Optional 'YYYY-MM-DD'. If given, returns the last revision made on or before that date, e.g. '2022-12-31' for 'the 2022 version' or '2023-07-31' for 'as of July 2023'.
        page: Page of the text to return (each page is ~20000 characters). Default 1.
        find: Optional search terms separated by '|'; only text around matches is returned.
    """
    try:
        info = _wiki_api(lang, {"action": "query", "titles": title, "redirects": 1, "prop": "info"})
        pages = info.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing"):
            return f"Page '{title}' not found on {lang}.wikipedia. Use wikipedia_search to find the exact title."
        resolved = pages[0]["title"]
        parse_params = {"action": "parse", "prop": "text", "disableeditsection": 1}
        rev_note = "latest revision"
        if date.strip():
            revs = _wiki_api(
                lang,
                {
                    "action": "query", "prop": "revisions", "titles": resolved, "rvlimit": 1,
                    "rvprop": "ids|timestamp", "rvdir": "older", "rvstart": f"{date.strip()}T23:59:59Z",
                },
            )
            rev_list = revs.get("query", {}).get("pages", [{}])[0].get("revisions", [])
            if not rev_list:
                return f"No revision of '{resolved}' exists on or before {date}."
            parse_params["oldid"] = rev_list[0]["revid"]
            rev_note = f"revision {rev_list[0]['revid']} from {rev_list[0]['timestamp']}"
        else:
            parse_params["page"] = resolved
        parsed = _wiki_api(lang, parse_params)
        if "error" in parsed:
            return f"Wikipedia error: {parsed['error'].get('info')}"
        text = _html_to_markdown(parsed["parse"]["text"])
    except Exception as e:
        return f"Error fetching Wikipedia page '{title}': {e}"
    header = f"Wikipedia ({lang}) page '{resolved}' — {rev_note}"
    return _find(text, find, header) if find.strip() else _paginate(text, page, header)


# ---------------------------------------------------------------- files

@tool
def read_file(file_path: str) -> str:
    """Reads a local file and returns its content as text: spreadsheets (all sheets as CSV), CSV, PDF, DOCX, code and plain text.
    For images use analyze_image, for audio use analyze_audio.

    Args:
        file_path: Path to the local file.
    """
    path = Path(file_path)
    if not path.exists():
        return f"File not found: {file_path}"
    ext = path.suffix.lower()
    try:
        if ext in {".xlsx", ".xls", ".xlsm"}:
            import pandas as pd

            sheets = pd.read_excel(path, sheet_name=None)
            return "\n\n".join(
                f"### Sheet '{name}' ({df.shape[0]} rows x {df.shape[1]} cols)\n{df.to_csv(index=False)}"
                for name, df in sheets.items()
            )
        if ext == ".pdf":
            return _pdf_to_text(path.read_bytes())[:100000]
        if ext == ".docx":
            with zipfile.ZipFile(path) as z:
                xml = z.read("word/document.xml").decode("utf8", errors="ignore")
            xml = re.sub(r"</w:p>", "\n", xml)
            return html.unescape(re.sub(r"<[^>]+>", "", xml))
        if ext in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}:
            return "This is an image. Use analyze_image(file_path, question) to inspect it."
        if ext in {".mp3", ".wav", ".m4a", ".ogg", ".flac"}:
            return "This is an audio file. Use analyze_audio(file_path, question) to listen to it."
        return path.read_text(encoding="utf8", errors="replace")[:100000]
    except Exception as e:
        return f"Error reading {file_path}: {e}"


@tool
def run_python_file(file_path: str) -> str:
    """Executes a local Python file in a separate process and returns its stdout and stderr.

    Args:
        file_path: Path to the .py file to execute.
    """
    path = Path(file_path)
    if not path.exists():
        return f"File not found: {file_path}"
    try:
        proc = subprocess.run(
            [sys.executable, str(path.resolve())],
            capture_output=True, text=True, timeout=180, cwd=str(path.parent),
        )
    except subprocess.TimeoutExpired as e:
        return f"Timed out after 180s. Partial stdout:\n{(e.stdout or '')[-5000:]}"
    out = f"Exit code: {proc.returncode}\nSTDOUT:\n{proc.stdout[-10000:]}"
    if proc.stderr.strip():
        out += f"\nSTDERR:\n{proc.stderr[-5000:]}"
    return out


# ---------------------------------------------------------------- gemini multimodal

_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
    ".webp": "image/webp", ".bmp": "image/bmp",
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4", ".ogg": "audio/ogg", ".flac": "audio/flac",
}


@lru_cache(maxsize=1)
def _genai_client():
    from google import genai

    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def _gemini_generate(contents: list) -> str:
    import gemini_pool

    def attempt(model: str) -> str:
        resp = _genai_client().models.generate_content(model=model, contents=contents)
        return resp.text or "(empty response)"

    return gemini_pool.call_with_pool(attempt)


def _file_part(file_path: str):
    from google.genai import types

    path = Path(file_path)
    mime = _MIME.get(path.suffix.lower(), "application/octet-stream")
    return types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)


@tool
def analyze_image(file_path: str, question: str) -> str:
    """Asks a vision model a question about a local image (photos, diagrams, chess boards, tables, handwriting).

    Args:
        file_path: Path to the local image file.
        question: What to find out. Be specific and ask for exhaustive detail (e.g. 'list every piece and its square').
    """
    if not Path(file_path).exists():
        return f"File not found: {file_path}"
    prompt = (
        "Examine the image very carefully and answer precisely. Describe every relevant detail; "
        f"if something is uncertain, say so.\n\nQuestion: {question}"
    )
    try:
        return _gemini_generate([_file_part(file_path), prompt])
    except Exception as e:
        return f"Image analysis failed: {e}"


@tool
def analyze_audio(file_path: str, question: str) -> str:
    """Listens to a local audio file: returns a full verbatim transcript followed by an answer to the question.

    Args:
        file_path: Path to the local audio file (mp3, wav, ...).
        question: What to find out from the recording.
    """
    if not Path(file_path).exists():
        return f"File not found: {file_path}"
    prompt = (
        "First write a complete, verbatim transcript of the recording. "
        f"Then, under a heading 'ANSWER:', answer this question precisely: {question}"
    )
    try:
        return _gemini_generate([_file_part(file_path), prompt])
    except Exception as e:
        return f"Audio analysis failed: {e}"


@tool
def analyze_youtube_video(url: str, question: str) -> str:
    """Watches a YouTube video (both video frames and audio) and answers a question about it.

    Args:
        url: The YouTube video URL.
        question: What to find out. Be specific (e.g. ask for timestamps, exact quotes, counts at each moment).
    """
    from google.genai import types

    prompt = (
        "Watch the whole video carefully, paying attention to both the visuals and the audio. "
        "Answer precisely, citing timestamps and exact quotes where relevant.\n\n"
        f"Question: {question}"
    )
    try:
        return _gemini_generate([types.Part(file_data=types.FileData(file_uri=url)), prompt])
    except Exception as e:
        return f"Video analysis failed: {e}. Try youtube_transcript for the spoken content."


@tool
def youtube_transcript(url: str) -> str:
    """Returns the timestamped transcript (captions) of a YouTube video, if available.

    Args:
        url: The YouTube video URL.
    """
    from youtube_transcript_api import YouTubeTranscriptApi

    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([\w-]{11})", url)
    if not m:
        return "Could not parse a YouTube video id from the URL."
    try:
        transcript = YouTubeTranscriptApi().fetch(m.group(1), languages=("en", "en-US", "en-GB"))
        return "\n".join(f"[{s.start:.0f}s] {s.text}" for s in transcript)
    except Exception as e:
        return f"Transcript unavailable: {e}. Use analyze_youtube_video instead."


ALL_TOOLS = [
    web_search,
    visit_webpage,
    wikipedia_search,
    wikipedia_page,
    read_file,
    run_python_file,
    analyze_image,
    analyze_audio,
    analyze_youtube_video,
    youtube_transcript,
]
