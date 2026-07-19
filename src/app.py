import streamlit as st
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
from tavily import TavilyClient
from groq import Groq
from typing import TypedDict, List, Dict
from fpdf import FPDF
from docx import Document
import numpy as np
import faiss
import fitz
import os
import tempfile
from io import BytesIO

load_dotenv(dotenv_path=r"C:\Users\Dell\OneDrive\Desktop\Ai_Research_Agent\.env")

st.set_page_config(
    page_title="Research Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Session state ──
for key, default in [
    ("dark_mode", True),
    ("messages", []),
    ("retrieved_chunks", []),
    ("agent_steps", []),
    ("references", []),
    ("depth", "Standard"),
    ("k_results", 5),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Theme ──
def get_css(dark):
    if dark:
        bg        = "#0f172a"
        sidebar   = "#111827"
        card      = "#1e293b"
        border    = "rgba(255,255,255,0.08)"
        text1     = "#f1f5f9"
        text2     = "#94a3b8"
        text3     = "#64748b"
        accent    = "#3b82f6"
        accent2   = "#1d4ed8"
        user_bg   = "#1d4ed8"
        bot_bg    = "#1e293b"
        success   = "#10b981"
        chip_bg   = "#1e3a5f"
        chip_text = "#93c5fd"
        inp_bg    = "#1e293b"
    else:
        bg        = "#f8fafc"
        sidebar   = "#ffffff"
        card      = "#ffffff"
        border    = "rgba(0,0,0,0.08)"
        text1     = "#0f172a"
        text2     = "#475569"
        text3     = "#94a3b8"
        accent    = "#2563eb"
        accent2   = "#1d4ed8"
        user_bg   = "#2563eb"
        bot_bg    = "#f1f5f9"
        success   = "#059669"
        chip_bg   = "#dbeafe"
        chip_text = "#1e40af"
        inp_bg    = "#ffffff"

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif !important; }}
.stApp {{ background: {bg} !important; }}
#MainMenu, footer {{ visibility: hidden; }}
.stDeployButton {{ display: none; }}

section[data-testid="stSidebar"] {{
    background: {sidebar} !important;
    border-right: 1px solid {border} !important;
    min-width: 270px !important;
    max-width: 270px !important;
}}
section[data-testid="stSidebar"] > div:first-child {{
    padding-top: 0 !important;
}}

.stButton > button {{
    width: 100%;
    background: transparent !important;
    color: {text2} !important;
    border: 1px solid {border} !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 8px 12px !important;
    text-align: left !important;
    transition: all 0.15s !important;
}}
.stButton > button:hover {{
    background: {chip_bg} !important;
    color: {chip_text} !important;
    border-color: {accent} !important;
}}
div[data-testid="column"]:first-child .stButton > button {{
    background: {accent} !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 8px rgba(37,99,235,0.4) !important;
    text-align: center !important;
}}
.stDownloadButton > button {{
    background: {chip_bg} !important;
    color: {chip_text} !important;
    border: 1px solid {border} !important;
    border-radius: 8px !important;
    font-size: 13px !important;
}}
.stTextArea textarea, .stTextInput input {{
    background: {inp_bg} !important;
    color: {text1} !important;
    border: 1px solid {border} !important;
    border-radius: 12px !important;
    font-size: 14px !important;
}}
.stTextArea textarea:focus, .stTextInput input:focus {{
    border-color: {accent} !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.15) !important;
}}
.stFileUploader {{
    background: {card} !important;
    border: 1px dashed {border} !important;
    border-radius: 10px !important;
}}
.stTabs [data-baseweb="tab-list"] {{
    background: {card} !important;
    border-radius: 10px !important;
    padding: 3px !important;
    border: 1px solid {border} !important;
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent !important;
    color: {text2} !important;
    border-radius: 8px !important;
    font-size: 12px !important;
    font-weight: 500 !important;
}}
.stTabs [aria-selected="true"] {{
    background: {accent} !important;
    color: white !important;
}}
.stExpander {{
    background: {card} !important;
    border: 1px solid {border} !important;
    border-radius: 10px !important;
    margin-bottom: 6px !important;
}}
details summary {{ color: {text1} !important; font-size: 13px !important; font-weight: 500 !important; }}
h1,h2,h3,h4,h5 {{ color: {text1} !important; }}
p, li {{ color: {text2} !important; }}
label {{ color: {text2} !important; font-size: 13px !important; }}
.stRadio label {{ color: {text2} !important; }}
.stRadio div {{ color: {text2} !important; }}

.sidebar-header {{
    padding: 20px 16px 16px;
    border-bottom: 1px solid {border};
    display: flex; align-items: center; gap: 10px;
    margin-bottom: 8px;
}}
.sidebar-logo {{
    width: 32px; height: 32px;
    background: linear-gradient(135deg, {accent} 0%, #7c3aed 100%);
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; flex-shrink: 0;
}}
.sidebar-title {{ font-size: 15px; font-weight: 700; color: {text1}; }}
.sidebar-sub {{ font-size: 11px; color: {text3}; }}
.sidebar-section {{
    padding: 12px 16px 6px;
    font-size: 10px; font-weight: 600;
    color: {text3};
    text-transform: uppercase; letter-spacing: 0.08em;
}}
.sidebar-divider {{ border: none; border-top: 1px solid {border}; margin: 8px 16px; }}
.sidebar-footer {{
    padding: 12px 16px;
    border-top: 1px solid {border};
    font-size: 12px; color: {text3};
}}
.depth-info {{
    font-size: 11px; color: {text3};
    padding: 4px 16px 8px;
    line-height: 1.8;
}}
.hist-item {{
    padding: 6px 16px;
    font-size: 13px; color: {text2};
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    border-radius: 6px; margin: 1px 8px; cursor: pointer;
}}
.ref-chip {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 4px 10px; border-radius: 20px;
    font-size: 11px; font-weight: 500;
    background: {chip_bg}; color: {chip_text};
    border: 1px solid {border};
    margin: 2px; max-width: 210px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
.chat-header {{
    padding: 14px 24px 12px;
    border-bottom: 1px solid {border};
    display: flex; align-items: center; justify-content: space-between;
    background: {bg};
}}
.chat-title {{
    font-size: 16px; font-weight: 600; color: {text1};
    display: flex; align-items: center; gap: 8px;
}}
.status-dot {{
    width: 8px; height: 8px; border-radius: 50%;
    background: {success}; display: inline-block;
    animation: pulse 2s infinite;
}}
@keyframes pulse {{ 0%,100% {{ opacity:1; }} 50% {{ opacity:0.4; }} }}
.status-text {{ font-size: 12px; color: {success}; font-weight: 500; }}
.user-msg {{ display: flex; justify-content: flex-end; margin: 10px 0; padding: 0 24px; }}
.user-bubble {{
    background: {user_bg}; color: white;
    padding: 10px 16px;
    border-radius: 18px 18px 4px 18px;
    max-width: 65%; font-size: 14px; line-height: 1.6;
    box-shadow: 0 2px 8px rgba(37,99,235,0.25);
}}
.bot-msg {{
    display: flex; align-items: flex-start; gap: 10px;
    margin: 10px 0; padding: 0 24px;
}}
.bot-avatar {{
    width: 28px; height: 28px;
    background: linear-gradient(135deg, {accent} 0%, #7c3aed 100%);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 14px; flex-shrink: 0; margin-top: 2px;
}}
.bot-content {{ flex: 1; max-width: 80%; }}
.bot-name {{ font-size: 12px; font-weight: 600; color: {chip_text}; margin-bottom: 4px; }}
.steps-row {{ display: flex; flex-wrap: wrap; gap: 5px; margin: 6px 0; }}
.step-chip {{
    display: inline-flex; align-items: center; gap: 4px;
    padding: 3px 10px; border-radius: 20px;
    font-size: 11px; font-weight: 500;
    background: rgba(16,185,129,0.1); color: {success};
    border: 1px solid rgba(16,185,129,0.2);
}}
.src-row {{ display: flex; flex-wrap: wrap; gap: 5px; margin: 6px 0; }}
.src-chip {{
    display: inline-flex; align-items: center; gap: 4px;
    padding: 3px 10px; border-radius: 20px;
    font-size: 11px; font-weight: 500;
    background: {chip_bg}; color: {chip_text};
    border: 1px solid {border};
}}
.chunk-card {{
    background: {card}; border: 1px solid {border};
    border-radius: 10px; padding: 10px 12px; margin-bottom: 8px;
}}
.chunk-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 5px; }}
.chunk-num {{ font-weight: 600; color: {text1}; font-size: 12px; }}
.chunk-body {{ color: {text2}; line-height: 1.5; font-size: 12px; }}
.chunk-url {{ color: {accent}; font-size: 11px; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.welcome-box {{ text-align: center; padding: 60px 24px 40px; }}
.welcome-icon {{ font-size: 48px; margin-bottom: 16px; }}
.welcome-title {{ font-size: 24px; font-weight: 700; color: {text1}; margin-bottom: 8px; }}
.welcome-sub {{ font-size: 14px; color: {text2}; max-width: 480px; margin: 0 auto; line-height: 1.7; }}
.report-area {{ padding: 0 24px; }}
</style>
"""

st.markdown(get_css(st.session_state.dark_mode), unsafe_allow_html=True)

# ── Models ──
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_clients():
    return (
        TavilyClient(api_key=os.getenv("TAVILY_API_KEY")),
        Groq(api_key=os.getenv("GROQ_API_KEY"))
    )

model = load_model()
tavily_client, groq_client = load_clients()

# ── Document processing ──
def extract_text_from_file(uploaded_file):
    name = uploaded_file.name.lower()
    text = ""
    if name.endswith(".pdf"):
        with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
            for page in doc:
                text += page.get_text()
    elif name.endswith(".docx"):
        doc = Document(BytesIO(uploaded_file.read()))
        for para in doc.paragraphs:
            text += para.text + "\n"
    elif name.endswith(".txt"):
        text = uploaded_file.read().decode("utf-8", errors="ignore")
    return text.strip()

def process_uploaded_files(uploaded_files):
    all_chunks = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    for file in uploaded_files:
        text = extract_text_from_file(file)
        if not text:
            continue
        for chunk in splitter.split_text(text):
            all_chunks.append({
                "chunk": chunk,
                "url": f"[Uploaded: {file.name}]",
                "source_type": "document"
            })
    if all_chunks:
        vectors = model.encode([c["chunk"] for c in all_chunks], show_progress_bar=False)
        for i, c in enumerate(all_chunks):
            c["vector"] = vectors[i]
    return all_chunks

# ── Confidence scoring ──
def score_confidence(chunk):
    url = chunk.get("url", "").lower()
    dist = chunk.get("distance", 1.0)
    source_type = chunk.get("source_type", "web")
    score = 0
    if any(d in url for d in ["arxiv.org", ".edu", ".gov", "nature.com",
                               "springer.com", "ieee.org", "acm.org", "pubmed"]):
        score += 3
    elif any(d in url for d in ["ibm.com", "microsoft.com", "google.com",
                                 "openai.com", "huggingface.co", "langchain.com"]):
        score += 2
    else:
        score += 1
    if dist < 0.5:
        score += 3
    elif dist < 0.8:
        score += 2
    elif dist < 1.2:
        score += 1
    if source_type == "document":
        score += 2
    if score >= 6:
        return "High"
    elif score >= 4:
        return "Medium"
    return "Low"

# ── RAG functions ──
def search_web(query, max_results=5):
    r = tavily_client.search(query=query, max_results=max_results, search_depth="advanced")
    return [{"content": x["content"], "url": x["url"], "source_type": "web"} for x in r["results"]]

def chunk_text(results):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = []
    for r in results:
        for c in splitter.split_text(r["content"]):
            chunks.append({"chunk": c, "url": r["url"], "source_type": r.get("source_type", "web")})
    return chunks

def embed_chunks(chunks):
    vectors = model.encode([c["chunk"] for c in chunks], show_progress_bar=False)
    for i, c in enumerate(chunks):
        c["vector"] = vectors[i]
    return chunks

def build_index(chunks):
    dim = len(chunks[0]["vector"])
    index = faiss.IndexFlatL2(dim)
    vecs = np.array([c["vector"] for c in chunks]).astype("float32")
    index.add(vecs)
    lookup = [{"chunk": c["chunk"], "url": c["url"], "source_type": c.get("source_type", "web")} for c in chunks]
    return index, lookup

def retrieve(query, index, lookup, k=5):
    qv = model.encode([query]).astype("float32")
    D, I = index.search(qv, k)
    return [{"chunk": lookup[i]["chunk"], "url": lookup[i]["url"],
             "source_type": lookup[i].get("source_type", "web"),
             "distance": float(D[0][j])} for j, i in enumerate(I[0])]

def generate_report(query, chunks, refs=[], depth="Standard"):
    context = ""
    for i, r in enumerate(chunks, 1):
        src_label = "Uploaded Document" if r.get("source_type") == "document" else r["url"]
        context += f"[Source {i}]: {src_label}\n{r['chunk']}\n\n"
    if refs:
        context += "\n[User References]:\n" + "\n".join(refs)

    depth_instruction = (
        "Write a concise 300-word summary. Cover only key points. Be brief." if depth == "Quick"
        else "Write a detailed 700-word report with full sections." if depth == "Standard"
        else "Write an exhaustive 1500+ word deep research report with maximum technical detail, examples, and analysis."
    )

    prompt1 = (
        "You are a senior academic researcher and technical writer. "
        "Write sections 1-4 of a research report. "
        "CRITICAL: Write ABOUT THE TOPIC — use sources as evidence, not as the subject. "
        "Every claim must have an inline citation like [Source N]. "
        "Be technical, specific, and dense.\n\n"
        f"Depth instruction: {depth_instruction}\n\n"
        f"Query: {query}\n\n"
        f"Context (evidence):\n{context}\n\n"
        "Write all 4 sections completely — do not stop early:\n\n"
        "## 1. EXECUTIVE SUMMARY\n"
        "100-150 words. What is this topic, why it matters, key takeaways.\n\n"
        "## 2. ARCHITECTURE OVERVIEW\n"
        "Explain the system/concept at a high level. Core design principles. "
        "Specific technical details from sources. Minimum 200 words.\n\n"
        "## 3. CORE COMPONENTS\n"
        "Break down each major component. For each: what it does, how it works technically, "
        "why it matters. Use numbered sub-sections. Cite sources inline.\n\n"
        "## 4. END-TO-END WORKFLOW\n"
        "Step-by-step execution from user input to final output. "
        "Number every step. Trace every stage. Minimum 150 words."
    )

    prompt2 = (
        "You are a senior academic researcher. "
        "Write sections 5-8 of a research report. "
        "Write ABOUT THE TOPIC — use sources as evidence. "
        "Every claim must cite [Source N] inline.\n\n"
        f"Query: {query}\n\n"
        f"Context (evidence):\n{context}\n\n"
        "Write all 4 sections completely:\n\n"
        "## 5. ADVANTAGES OVER TRADITIONAL APPROACHES\n"
        "First write a comparison table:\n"
        "| Feature | Traditional Approach | This System |\n"
        "|---|---|---|\n"
        "At least 6 rows with real technical differences. "
        "Then 2 paragraphs of analysis with citations.\n\n"
        "## 6. CHALLENGES AND TRADE-OFFS\n"
        "Latency, token cost, coordination complexity, hallucination risks, scalability. "
        "Use specific numbers or examples from sources. Minimum 150 words.\n\n"
        "## 7. RESEARCH GAPS\n"
        "3-4 specific underexplored areas. Each gap: 2-3 sentences "
        "explaining what is missing and why it matters.\n\n"
        "## 8. REFERENCES\n"
        "List every source exactly as cited:\n"
        "[Source 1]: <full URL or document name>\n"
        "[Source 2]: <full URL or document name>\n"
        "Continue for all sources. Do not leave this empty."
    )

    r1 = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt1}],
        temperature=0.3, max_tokens=3000
    )
    r2 = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt2}],
        temperature=0.3, max_tokens=3000
    )
    return r1.choices[0].message.content + "\n\n" + r2.choices[0].message.content

# ── Agent ──
class AgentState(TypedDict):
    query: str
    search_results: List[Dict]
    chunks: List[Dict]
    embedded_chunks: List[Dict]
    doc_chunks: List[Dict]
    retrieved_chunks: List[Dict]
    grade: str
    report: str
    search_count: int
    steps: List[str]
    references: List[str]
    k_results: int
    depth: str

def search_node(s):
    r = search_web(s["query"], max_results=s.get("k_results", 5))
    n = s["search_count"] + 1
    return {**s, "search_results": r, "search_count": n,
            "steps": s["steps"] + [f"🔍 Search #{n} — {len(r)} pages"]}

def chunk_node(s):
    c = chunk_text(s["search_results"])
    return {**s, "chunks": c, "steps": s["steps"] + [f"✂️ {len(c)} chunks"]}

def embed_node(s):
    e = embed_chunks(s["chunks"])
    return {**s, "embedded_chunks": e, "steps": s["steps"] + ["🔢 Embedded"]}

def retrieve_node(s):
    all_chunks = s["embedded_chunks"] + s.get("doc_chunks", [])
    if not all_chunks:
        return {**s, "retrieved_chunks": [], "steps": s["steps"] + ["⚠️ No chunks"]}
    idx, lk = build_index(all_chunks)
    k = min(s.get("k_results", 5), len(all_chunks))
    r = retrieve(s["query"], idx, lk, k=k)
    doc_c = sum(1 for x in r if x.get("source_type") == "document")
    web_c = len(r) - doc_c
    return {**s, "retrieved_chunks": r,
            "steps": s["steps"] + [f"🎯 {web_c} web + {doc_c} doc chunks"]}

def grade_node(s):
    ct = "\n".join([r["chunk"][:200] for r in s["retrieved_chunks"]])
    p = f"Query: {s['query']}\n\nChunks:\n{ct}\n\nSufficient for a detailed research report? YES or NO only."
    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": p}],
        temperature=0
    )
    g = "sufficient" if "YES" in resp.choices[0].message.content.upper() else "insufficient"
    return {**s, "grade": g, "steps": s["steps"] + [f"⚖️ {g.capitalize()}"]}

def generate_node(s):
    r = generate_report(s["query"], s["retrieved_chunks"], s["references"], s.get("depth", "Standard"))
    return {**s, "report": r, "steps": s["steps"] + ["✅ Report ready"]}

def decide_next(s):
    max_s = {"Quick": 1, "Standard": 3, "Deep Research": 5}.get(s.get("depth", "Standard"), 3)
    return "generate" if s["grade"] == "sufficient" or s["search_count"] >= max_s else "search"

@st.cache_resource
def build_agent():
    wf = StateGraph(AgentState)
    for name, fn in [("search", search_node), ("chunk", chunk_node), ("embed", embed_node),
                     ("retrieve", retrieve_node), ("grade", grade_node), ("generate", generate_node)]:
        wf.add_node(name, fn)
    wf.add_edge("search", "chunk")
    wf.add_edge("chunk", "embed")
    wf.add_edge("embed", "retrieve")
    wf.add_edge("retrieve", "grade")
    wf.add_conditional_edges("grade", decide_next, {"generate": "generate", "search": "search"})
    wf.add_edge("generate", END)
    wf.set_entry_point("search")
    return wf.compile()

agent = build_agent()

# ── Export ──
def export_pdf(text, query):
    pdf = FPDF()
    pdf.set_margins(20, 20, 20)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(170, 10, "Research Report", ln=True, align="C")
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 10)
    q = query[:120].encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(170, 7, f"Query: {q}")
    pdf.ln(4)
    pdf.set_font("Helvetica", size=10)
    for line in text.split("\n"):
        clean = line.strip().encode("latin-1", "replace").decode("latin-1")
        if not clean:
            pdf.ln(3)
        else:
            try:
                pdf.multi_cell(170, 6, clean)
            except Exception:
                pass
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    pdf.output(tmp.name)
    return tmp.name

def export_docx(text, query):
    doc = Document()
    doc.add_heading("Research Report", 0)
    doc.add_paragraph(f"Query: {query}")
    doc.add_paragraph("")
    for line in text.split("\n"):
        if line.startswith("# "):
            doc.add_heading(line[2:], level=1)
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=2)
        elif line.startswith("### "):
            doc.add_heading(line[4:], level=3)
        elif line.strip() == "":
            doc.add_paragraph("")
        else:
            doc.add_paragraph(line)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".docx")
    doc.save(tmp.name)
    return tmp.name

# ════════════════════════════════
# SIDEBAR
# ════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        <div class="sidebar-logo">🧠</div>
        <div>
            <div class="sidebar-title">Research Agent</div>
            <div class="sidebar-sub">LLaMA 3.3 70B · Agentic RAG</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("＋  New session"):
        for k in ["messages", "retrieved_chunks", "agent_steps"]:
            st.session_state[k] = []
        st.rerun()

    # Theme
    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([4, 1])
    with c1:
        st.markdown("<div class='sidebar-section'>Appearance</div>", unsafe_allow_html=True)
    with c2:
        if st.button("🌙" if st.session_state.dark_mode else "☀️", key="theme"):
            st.session_state.dark_mode = not st.session_state.dark_mode
            st.rerun()

    # Depth selector
    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-section'>🔬 Research Depth</div>", unsafe_allow_html=True)
    depth = st.radio("depth", ["Quick", "Standard", "Deep Research"],
                     index=["Quick", "Standard", "Deep Research"].index(st.session_state.depth),
                     label_visibility="collapsed")
    st.session_state.depth = depth
    depth_config = {
        "Quick":         (3,  1, "3 sources · 300 words · 1 search"),
        "Standard":      (5,  3, "5 sources · 700 words · 3 searches"),
        "Deep Research": (10, 5, "10 sources · 1500+ words · 5 searches"),
    }
    k_val, _, info_text = depth_config[depth]
    st.session_state.k_results = k_val
    st.markdown(f"<div class='depth-info'>{info_text}</div>", unsafe_allow_html=True)

    # References
    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-section'>📎 References</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload PDF/DOCX/TXT", type=["pdf", "txt", "docx"],
                                accept_multiple_files=True, label_visibility="collapsed")
    url_in = st.text_input("Paste a URL", placeholder="https://arxiv.org/...",
                           label_visibility="collapsed")
    if st.button("➕ Add URL") and url_in.strip():
        st.session_state.references.append(url_in.strip())
        st.success("Added!")

    if st.session_state.references:
        st.markdown("<div class='sidebar-section'>Saved</div>", unsafe_allow_html=True)
        for i, ref in enumerate(st.session_state.references):
            ca, cb = st.columns([5, 1])
            with ca:
                st.markdown(f"<div class='ref-chip'>🔗 {ref[:30]}...</div>", unsafe_allow_html=True)
            with cb:
                if st.button("✕", key=f"d{i}"):
                    st.session_state.references.pop(i)
                    st.rerun()

    # History
    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-section'>Recent</div>", unsafe_allow_html=True)
    user_msgs = [m for m in st.session_state.messages if m["role"] == "user"]
    if user_msgs:
        for m in user_msgs[-5:]:
            st.markdown(f"<div class='hist-item'>💬 {m['content'][:38]}...</div>",
                        unsafe_allow_html=True)
    else:
        st.markdown("<div class='depth-info'>No sessions yet</div>", unsafe_allow_html=True)

    # Footer
    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="sidebar-footer">
        <strong>Hamza Shaikh</strong><br>
        B.Tech AI & ML · PPSU · 2023–27
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════
# MAIN
# ════════════════════════════════
st.markdown("""
<div class="chat-header">
    <div class="chat-title">
        <span class="status-dot"></span> Research Intelligence
    </div>
    <div class="status-text">Agent ready</div>
</div>
""", unsafe_allow_html=True)

if not st.session_state.messages:
    st.markdown("""
    <div class="welcome-box">
        <div class="welcome-icon">🔬</div>
        <div class="welcome-title">What do you want to research today?</div>
        <div class="welcome-sub">
            Ask any research question. The agent searches the live web,
            retrieves relevant sources, reasons over them, and produces
            a comprehensive structured report — with citations.
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"""
            <div class="user-msg">
                <div class="user-bubble">{msg['content']}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            steps_html = ""
            if msg.get("steps"):
                chips = " ".join([f"<span class='step-chip'>{s}</span>" for s in msg["steps"]])
                steps_html = f"<div class='steps-row'>{chips}</div>"
            src_html = ""
            if msg.get("sources"):
                chips = " ".join([f"<span class='src-chip'>🔗 {s[:40]}...</span>" for s in msg["sources"]])
                src_html = f"<div class='src-row'>{chips}</div>"
            st.markdown(f"""
            <div class="bot-msg">
                <div class="bot-avatar">🧠</div>
                <div class="bot-content">
                    <div class="bot-name">Research Agent</div>
                    {steps_html}
                    {src_html}
                </div>
            </div>
            """, unsafe_allow_html=True)
            with st.container():
                st.markdown(msg["content"])

# Sources expander
if st.session_state.retrieved_chunks:
    with st.expander(f"📡 View {len(st.session_state.retrieved_chunks)} retrieved sources"):
        tab1, tab2 = st.tabs(["Sources", "Agent Reasoning"])
        with tab1:
            for i, chunk in enumerate(st.session_state.retrieved_chunks, 1):
                d = chunk["distance"]
                rel = "High" if d < 0.7 else "Medium" if d < 1.0 else "Low"
                col = "#10b981" if d < 0.7 else "#f59e0b" if d < 1.0 else "#f87171"
                confidence = score_confidence(chunk)
                conf_color = {"High": "#10b981", "Medium": "#f59e0b", "Low": "#f87171"}[confidence]
                src_type = "📄 Doc" if chunk.get("source_type") == "document" else "🌐 Web"
                st.markdown(f"""
                <div class="chunk-card">
                    <div class="chunk-header">
                        <span class="chunk-num">Source {i} · {src_type}</span>
                        <span style="display:flex;gap:4px;">
                            <span style="font-size:11px;padding:2px 8px;border-radius:20px;
                            background:rgba(0,0,0,0.05);color:{col};font-weight:600;">
                            {rel} · {d:.2f}</span>
                            <span style="font-size:11px;padding:2px 8px;border-radius:20px;
                            background:rgba(0,0,0,0.05);color:{conf_color};font-weight:600;">
                            ⭐ {confidence}</span>
                        </span>
                    </div>
                    <div class="chunk-body">{chunk['chunk'][:250]}...</div>
                    <div class="chunk-url">🔗 {chunk['url']}</div>
                </div>
                """, unsafe_allow_html=True)
        with tab2:
            if st.session_state.agent_steps:
                for step in st.session_state.agent_steps:
                    st.markdown(f"<div class='step-chip' style='display:inline-flex;margin:3px 0;'>{step}</div><br>",
                                unsafe_allow_html=True)

# Export expander
last = next((m for m in reversed(st.session_state.messages) if m["role"] == "assistant"), None)
if last:
    with st.expander("⬇️ Export report"):
        c1, c2 = st.columns(2)
        with c1:
            pdf_p = export_pdf(last["content"], last.get("query", "Research Query"))
            with open(pdf_p, "rb") as f:
                st.download_button("📄 PDF", f, file_name="report.pdf",
                                   mime="application/pdf", use_container_width=True)
        with c2:
            docx_p = export_docx(last["content"], last.get("query", "Research Query"))
            with open(docx_p, "rb") as f:
                st.download_button("📝 Word", f, file_name="report.docx",
                                   mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                   use_container_width=True)

# Input
st.markdown("<br>", unsafe_allow_html=True)
query = st.text_area("query", placeholder="Ask a research question...",
                     height=80, label_visibility="collapsed")
c1, c2, c3 = st.columns([3, 1, 1])
with c1:
    run = st.button("🔍  Run Research", use_container_width=True)
with c2:
    if st.button("🗑️  Clear", use_container_width=True):
        for k in ["messages", "retrieved_chunks", "agent_steps"]:
            st.session_state[k] = []
        st.rerun()
with c3:
    if st.button("➕  New", use_container_width=True):
        for k in ["messages", "retrieved_chunks", "agent_steps"]:
            st.session_state[k] = []
        st.rerun()

if run and query.strip():
    st.session_state.messages.append({"role": "user", "content": query.strip()})

    doc_chunks = []
    if uploaded:
        with st.spinner("📄 Processing uploaded documents..."):
            doc_chunks = process_uploaded_files(uploaded)
        if doc_chunks:
            st.success(f"✅ Indexed {len(doc_chunks)} chunks from {len(uploaded)} file(s)")

    with st.spinner(f"🧠 Researching [{st.session_state.depth}] — please wait..."):
        state = {
            "query": query.strip(),
            "search_results": [], "chunks": [], "embedded_chunks": [],
            "doc_chunks": doc_chunks,
            "retrieved_chunks": [], "grade": "", "report": "",
            "search_count": 0, "steps": [],
            "references": st.session_state.references,
            "k_results": st.session_state.k_results,
            "depth": st.session_state.depth
        }
        out = agent.invoke(state)

    st.session_state.retrieved_chunks = out["retrieved_chunks"]
    st.session_state.agent_steps = out["steps"]
    sources = list(set([r["url"] for r in out["retrieved_chunks"]]))
    st.session_state.messages.append({
        "role": "assistant",
        "content": out["report"],
        "steps": out["steps"],
        "sources": sources,
        "query": query.strip()
    })
    st.rerun()
