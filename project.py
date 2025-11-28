# AI Agent = We call it gent Loops were the agents observe, plan, act, reflect
import os
import re
import inspect
from typing import *

import streamlit as st
from dotenv import load_dotenv

load_dotenv()  

from pydantic import BaseModel, Field, PrivateAttr
from pydantic.config import ConfigDict
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from crewai_tools import YoutubeChannelSearchTool
from yt_dlp import YoutubeDL
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound


st.set_page_config(page_title="CrewAI + YouTube Channel Blog", page_icon="🎬", layout="wide")
DEFAULT_MODEL = os.getenv("OPENAI_MODEL_NAME", "gpt-4o")
DEFAULT_CHANNEL_VIDEOS_URL = os.getenv(
    "YOUTUBE_CHANNEL_VIDEOS_URL",
    "https://www.youtube.com/@codebasics/videos"
)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

if not OPENAI_API_KEY:
    st.warning("OPENAI_API_KEY is not set. Add it to a .env file or your environment before running.")


TOKEN_PRESETS: Dict[str, Dict[str, float]] = {
    "Ultra-Saver (min)": {"max_tokens": 256,  "temperature": 0.2},
    "Saver":             {"max_tokens": 512,  "temperature": 0.25},
    "Balanced":          {"max_tokens": 1024, "temperature": 0.30},
    "Detailed":          {"max_tokens": 2048, "temperature": 0.35},
    "Max (verbose)":     {"max_tokens": 4096, "temperature": 0.40},
}

def make_llm(model_name: str, preset_key: str) -> LLM:
    p = TOKEN_PRESETS[preset_key]
    return LLM(
        model=f"openai/{model_name}",
        temperature=p["temperature"],
        max_tokens=int(p["max_tokens"]),
    )
VIDEOS_URL_RE = re.compile(r"^https?://(www\.)?youtube\.com/[^?#]+/videos/?$", re.I)
HANDLE_EXTRACT_RE = re.compile(r"/@([^/]+)", re.I)
UCID_EXTRACT_RE = re.compile(r"/channel/(UC[0-9A-Za-z_-]{20,})", re.I)

def require_videos_url(s: str) -> str:
    s = (s or "").strip()
    if not VIDEOS_URL_RE.match(s):
        raise ValueError(
            "Please paste the FULL channel videos URL, e.g. https://www.youtube.com/@codebasics/videos"
        )
    return s
def strip_videos_tab(videos_url: str) -> str:
    return re.sub(r"/videos/?$", "", videos_url, flags=re.I)
def expand_query(q: str) -> List[str]:
    q_norm = (q or "").strip()
    variants = [q_norm]
    lower = q_norm.lower()
    if lower == "rag":
        variants += [
            "retrieval augmented generation",
            "retrieval-augmented generation",
            "RAG pipeline",
            "RAG vs fine-tuning",
            "RAG vs finetuning",
            "RAG with vector database",
            "RAG in LangChain",
            "RAG in LlamaIndex",
        ]
    elif lower in {"llm", "llms"}:
        variants += ["large language model", "large language models"]
    if " " in lower:
        variants.append(lower.replace(" ", "-"))
        variants.append(lower.replace("-", " "))
    seen = set()
    uniq = []
    for v in variants:
        if v and v.lower() not in seen:
            uniq.append(v)
            seen.add(v.lower())
    return uniq
def looks_empty_or_none(output: Any) -> bool:
    if output is None:
        return True
    if isinstance(output, (list, tuple, dict)) and len(output) == 0:
        return True
    if isinstance(output, str):
        text = output.strip().lower()
        if not text:
            return True
        if "no relevant content found" in text:
            return True
    return False

def _mmss(seconds: float) -> str:
    s = int(seconds)
    m = s // 60
    s = s % 60
    return f"{m:02d}:{s:02d}"

def fetch_transcript_snippets(video_id: str, terms: List[str], max_hits: int = 3) -> List[str]:
    terms_l = [t.lower() for t in terms if t]
    hits: List[str] = []
    try:
        tr = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
    except (TranscriptsDisabled, NoTranscriptFound, Exception):
        return hits
    for seg in tr:
        txt = seg.get("text", "")
        if not txt:
            continue
        low = txt.lower()
        if any(t in low for t in terms_l):
            ts = _mmss(seg.get("start", 0.0))
            hits.append(f"[{ts}] {txt}")
            if len(hits) >= max_hits:
                break
    return hits

def yt_dlp_channel_search(channel_base_url: str, query: str, limit: int = 10, want_snippets: bool = True) -> str:
    """
    Returns a Markdown block with top matches from the channel's /videos page.
    """
    url = f"{channel_base_url}/videos"
    ydl_opts = {
        "quiet": True,
        "skip_download": True,
        "extract_flat": True,  # faster; we only need metadata + video ids
        "playlistend": 100,    # scan up to first 100 recent uploads
    }
    results_md: List[str] = []
    ql = query.lower()

    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        entries = info.get("entries", []) if isinstance(info, dict) else []
        for e in entries:
            title = (e.get("title") or "").strip()
            desc = (e.get("description") or "")  # sometimes missing with extract_flat
            vid_id = e.get("id")
            if not vid_id or not title:
                continue
            hay = f"{title}\n{desc}".lower()
            if ql in hay or any(v in hay for v in [t for t in expand_query(query) if t.lower() != ql]):
                video_url = f"https://www.youtube.com/watch?v={vid_id}"
                md = f"- **{title}**  \n  {video_url}"
                if want_snippets:
                    terms = expand_query(query)[:6]
                    snips = fetch_transcript_snippets(vid_id, terms, max_hits=3)
                    if snips:
                        md += "\n  " + "\n  ".join(f"• {s}" for s in snips)
                results_md.append(md)
                if len(results_md) >= limit:
                    break

    if not results_md:
        return "No live fallback results."
    msg = "FALLBACK_RESULTS (yt_dlp live scan)\n\n" + "\n".join(results_md)
    return msg

class SearchArgs(BaseModel):
    search_query: str = Field(..., description="Text to search in this channel")
    expand: bool = Field(default=True, description="Try smart query expansion if first search returns nothing")
    max_variants: int = Field(default=6, description="Max expansion variants to try")
    fallback_limit: int = Field(default=6, description="Max results to return from live fallback scan")
    fallback_snippets: bool = Field(default=True, description="Include transcript snippets in fallback")

class FixedChannelYouTubeSearchTool(BaseTool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "Search a YouTube Channel "
    description: str = "Semantic search within ONE fixed YouTube channel. Input: search_query (+ expansion + live fallback)"
    args_schema: Type[BaseModel] = SearchArgs

    channel_videos_url: str
    base_channel_url: str
    chosen_identifier: str
    identifier_type: str

    _inner: Any = PrivateAttr(default=None)
    _run_accepts_url: bool = PrivateAttr(default=False)
    _run_accepts_handle: bool = PrivateAttr(default=False)

    def __init__(self, channel_videos_url: str):
        channel_videos_url = require_videos_url(channel_videos_url)
        base_channel_url = strip_videos_tab(channel_videos_url)

        handle = None
        ucid = None
        m = HANDLE_EXTRACT_RE.search(base_channel_url)
        if m:
            handle = f"@{m.group(1)}"
        else:
            m2 = UCID_EXTRACT_RE.search(base_channel_url)
            if m2:
                ucid = m2.group(1)
        if not handle and not ucid:
            raise ValueError("Could not extract @handle or UCID; use /@handle/videos or /channel/UC.../videos")

        chosen_identifier = handle if handle else ucid
        identifier_type = "handle" if handle else "ucid"

        super().__init__(
            channel_videos_url=channel_videos_url,
            base_channel_url=base_channel_url,
            chosen_identifier=chosen_identifier,
            identifier_type=identifier_type,
        )
        built = False
        try:
            self._inner = YoutubeChannelSearchTool(youtube_channel_url=self.base_channel_url)
            built = True
        except TypeError:
            pass
        if not built:
            try:
                self._inner = YoutubeChannelSearchTool(youtube_channel_handle=self.chosen_identifier)
                built = True
            except TypeError:
                self._inner = YoutubeChannelSearchTool(self.base_channel_url)
        try:
            sig = inspect.signature(self._inner.run)
            self._run_accepts_url = ("youtube_channel_url" in sig.parameters)
            self._run_accepts_handle = ("youtube_channel_handle" in sig.parameters)
        except Exception:
            self._run_accepts_url = False
            self._run_accepts_handle = True

    def _call_inner(self, search_query: str) -> Any:
        if self._run_accepts_url:
            return self._inner.run(
                search_query=search_query,
                youtube_channel_url=self.base_channel_url
            )
        if self._run_accepts_handle:
            return self._inner.run(
                search_query=search_query,
                youtube_channel_handle=self.chosen_identifier
            )
        try:
            return self._inner.run(search_query=search_query)
        except TypeError:
            return self._inner.run(
                search_query=search_query,
                youtube_channel=self.base_channel_url
            )

    def _run(
        self,
        search_query: str,
        expand: bool = True,
        max_variants: int = 6,
        fallback_limit: int = 6,
        fallback_snippets: bool = True,
        **kwargs: Any
    ) -> Any:
        # 1) Try original query with inner tool
        out = self._call_inner(search_query)
        if not looks_empty_or_none(out):
            return out

        # 2) Try expansions with inner tool
        if expand:
            for v in expand_query(search_query)[:max(1, int(max_variants))]:
                if v == search_query:
                    continue
                out_v = self._call_inner(v)
                if not looks_empty_or_none(out_v):
                    if isinstance(out_v, str):
                        return f"(Matched variant: {v})\n\n{out_v}"
                    return out_v

        # 3) Live fallback: yt_dlp scan of channel’s videos + transcript snippets
        fallback_md = yt_dlp_channel_search(
            self.base_channel_url,
            search_query,
            limit=int(fallback_limit),
            want_snippets=bool(fallback_snippets)
        )
        return fallback_md
    
st.title("🎬 CrewAI Agents: Blog from a YouTube Channel (videos URL + live fallback)")
st.caption("Python 3.11 • Streamlit • OpenAI 4o • Token-budget presets")

with st.sidebar:
    st.header("Controls")

    channel_videos_url = st.text_input(
        "Paste the channel's **/videos** URL",
        value=DEFAULT_CHANNEL_VIDEOS_URL,
        help="Example: https://www.youtube.com/@codebasics/videos",
    )

    model_name = st.selectbox(
        "OpenAI model",
        options=["gpt-4o", "gpt-4o-mini"],
        index=0,
        help="gpt-4o recommended for quality; 4o-mini for cost savings.",
    )

    preset_key = st.radio(
        "Token budget preset",
        options=list(TOKEN_PRESETS.keys()),
        index=1,
        help="Five levels to manage token spend.",
    )

    search_depth = st.slider(
        "Search depth (how many top videos to consider)",
        min_value=1, max_value=10, value=3,
        help="Smaller = fewer RAG chunks (cheaper); Larger = more thorough.",
    )

    enable_memory = st.toggle(
        "Enable agent memory (uses more tokens)",
        value=False,
        help="Writer will remember the researcher's brief internally."
    )

    expand_queries = st.toggle(
        "Expand acronyms/keywords if no results",
        value=True,
        help="Tries variants like 'RAG' → 'retrieval augmented generation', etc."
    )

    max_variants = st.slider(
        "Max expansion variants to try",
        min_value=1, max_value=10, value=6,
        help="How many alternative queries to try if the first search returns no results."
    )

    fallback_limit = st.slider(
        "Live fallback: max results",
        min_value=1, max_value=12, value=6,
        help="How many videos to return from the live yt_dlp scan when the tool finds nothing."
    )

    fallback_snippets = st.toggle(
        "Include transcript snippets (live fallback)",
        value=True,
        help="Pull a few matching transcript lines with timestamps if available."
    )

col1, col2 = st.columns([2, 1])
with col1:
    topic = st.text_input(
        "Enter a topic for the blog",
        value="What is AI?",
        help="Agents will search the fixed channel and write a blog post."
    )
with col2:
    st.info("Live fallback kicks in when the tool returns nothing (solves 'fresh video' lag).", icon="💡")

run_clicked = st.button("▶️ Run Agents", type="primary")

# ---------------------
# Agents & Tasks
# ---------------------
def build_agents(search_tool: FixedChannelYouTubeSearchTool, llm_obj: LLM, memory: bool):
    researcher = Agent(
        role="Blog Researcher from YouTube Videos",
        goal=(
            "Find the single best-matching video and collect detailed notes/transcript snippets "
            "for {topic} from the fixed channel."
        ),
        backstory=(
            "Expert in AI, Data Science, Machine Learning, and GenAI content analysis, "
            "producing accurate, source-linked notes."
        ),
        tools=[search_tool],
        verbose=True,
        memory=memory,
        allow_delegation=True,
        llm=llm_obj,
    )

    writer = Agent(
        role="Blog Writer",
        goal="Write an engaging, accurate blog post about {topic} using the research brief.",
        backstory="You simplify complex topics and produce clear, well-structured posts with citations.",
        tools=[search_tool],
        verbose=True,
        memory=memory,
        allow_delegation=False,
        llm=llm_obj,
    )
    return researcher, writer


def build_tasks(researcher: Agent, writer: Agent, search_tool: FixedChannelYouTubeSearchTool, top_n: int):
    research_task = Task(
        description=(
            "Use the Search a YouTube Channel tool to search the channel for videos related to '{topic}'. "
            f"Limit consideration to the top {top_n} most relevant results. "
            "Extract key points and transcript excerpts with timestamps if available.\n\n"
            f"When calling the tool, set expand={'true' if expand_queries else 'false'}, "
            f"max_variants={max_variants}, fallback_limit={fallback_limit}, "
            f"fallback_snippets={'true' if fallback_snippets else 'false'}."
        ),
        expected_output=(
            "A 3-paragraph research brief: "
            "1) why the selected video matches the topic, "
            "2) key technical points with short quotes/timestamps, "
            "3) bullet list of source URL(s)."
        ),
        tools=[search_tool],
        agent=researcher,
        output_file="research-brief.md",
    )

    write_task = Task(
        description=(
            "Using the research brief, write a concise blog post on '{topic}'. "
            "Include an intro, 3–5 subheadings, and a short conclusion with a clear takeaway. "
            "Cite the video (URL + title) at the end."
        ),
        expected_output="A polished Markdown blog post ready to publish.",
        tools=[search_tool],
        agent=writer,
        async_execution=False,
        output_file="new-blog-post.md",
    )

    return research_task, write_task

# ---------------------
# Execute Crew
# ---------------------
def run_crew(channel_videos_url_in: str):
    fixed_tool = FixedChannelYouTubeSearchTool(channel_videos_url_in)
    llm_obj = make_llm(model_name, preset_key)

    researcher, writer = build_agents(fixed_tool, llm_obj, enable_memory)
    research_task, write_task = build_tasks(researcher, writer, fixed_tool, search_depth)

    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, write_task],
        process=Process.sequential,
        memory=enable_memory,
        cache=True,
        max_rpm=100,
        share_crew=True,
    )

    with st.spinner("Running agents…"):
        return crew.kickoff(inputs={
            "topic": topic,
            "expand": expand_queries,
            "max_variants": max_variants,
            "fallback_limit": fallback_limit,
            "fallback_snippets": fallback_snippets
        })

# ---------------------
# Run & Display
# ---------------------
if run_clicked:
    try:
        videos_url = require_videos_url(channel_videos_url)  # must be /videos
        final_output = run_crew(videos_url)

        st.success("Agents finished! Scroll for outputs.")
        st.write("")

        brief_text = None
        blog_text = None
        if os.path.exists("research-brief.md"):
            with open("research-brief.md", "r", encoding="utf-8") as f:
                brief_text = f.read()
        if os.path.exists("new-blog-post.md"):
            with open("new-blog-post.md", "r", encoding="utf-8") as f:
                blog_text = f.read()

        tab1, tab2, tab3 = st.tabs(["Research Brief", "Blog (Markdown)", "Raw Result"])

        with tab1:
            if brief_text:
                st.markdown(brief_text)
                st.download_button("Download research-brief.md", brief_text, "research-brief.md", "text/markdown")
            else:
                st.info("No research brief file found. Try again or check logs.")

        with tab2:
            if blog_text:
                st.markdown(blog_text)
                st.download_button("Download new-blog-post.md", blog_text, "new-blog-post.md", "text/markdown")
            else:
                st.info("No blog markdown file found. Try again or check logs.")

        with tab3:
            st.code(str(final_output))

        st.divider()
        st.subheader("Token Budget Preset Recap")
        p = TOKEN_PRESETS[preset_key]
        st.write(f"**Preset:** {preset_key} — max_tokens={p['max_tokens']} • temperature={p['temperature']}")
        st.caption("Lower presets cap the response length (cheaper). Increase Search depth for more thorough RAG.")

    except Exception as e:
        st.error(
            "Channel/LLM issue.\n"
            "Paste a FULL channel videos URL like:\n"
            "https://www.youtube.com/@codebasics/videos\n\n"
            f"Details: {e}"
        )
        st.exception(e)

# ---------------------
# Footer / help
# ---------------------
with st.expander("Setup & Notes"):
    st.markdown(
        """
        **Quickstart**
        1) Create/activate Python 3.11 virtualenv  
        2) `pip install -U crewai crewai-tools litellm streamlit python-dotenv yt_dlp youtube-transcript-api`  
        3) Create `.env` with `OPENAI_API_KEY`, optional `OPENAI_MODEL_NAME`, `YOUTUBE_CHANNEL_VIDEOS_URL`  
        4) `streamlit run app.py`

        **How it avoids misses**
        - Tool runs first (semantic search).  
        - If empty → **live fallback** scans the channel’s /videos with `yt_dlp`, and optionally
          fetches a few transcript lines with timestamps. This catches **brand-new uploads** like
          “RAG vs Fine-Tuning vs Prompt Engineering” that aren’t indexed yet.
        """
    )
