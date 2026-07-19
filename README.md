# 🧠 AI Research & Competitor Intelligence Agent

> An agentic RAG system that autonomously searches the live web, retrieves and indexes relevant sources, reasons over them, and generates comprehensive structured research reports — with citations.

---

## 📌 Project Overview

This is a Sem 7 Major Project built as part of the B.Tech AI & ML program at P.P. Savani University (Batch 2023–27). The system implements an **Agentic Retrieval-Augmented Generation (RAG)** pipeline orchestrated by **LangGraph**, powered by **Groq's LLaMA 3.3 70B**, and deployed as a **Streamlit** web application.

The project is designed for researchers and academics who need to quickly understand a topic, discover related work, or analyze competitors in their field — without manual Googling or reading dozens of papers.

---

## 🎯 Key Features

- **Agentic RAG pipeline** — Multi-step reasoning loop that searches, retrieves, grades quality, and re-searches if needed
- **Live web retrieval** — Powered by Tavily API for real-time search results
- **Semantic retrieval** — FAISS vector store with sentence-transformer embeddings
- **Document upload** — Upload your own PDFs, DOCX, or TXT files as additional knowledge sources
- **Research depth selector** — Quick (300 words), Standard (700 words), or Deep Research (1500+ words)
- **Source confidence scoring** — Rates sources as High / Medium / Low based on domain authority, retrieval similarity, and source type
- **Structured 8-section reports** — Executive Summary, Architecture, Components, Workflow, Advantages, Challenges, Research Gaps, References
- **Export reports** — Download as PDF or Word (.docx)
- **Dark / Light mode** — Toggle between themes
- **Chat history** — Session-based conversation memory

---

## 🏗️ System Architecture

```
User Query
    ↓
LangGraph Agent
    ↓
Tavily Web Search  ←─── re-search if grade = insufficient
    ↓
Chunk text (300-500 tokens)
    ↓
Embed with sentence-transformers (all-MiniLM-L6-v2)
    ↓
FAISS vector store (semantic similarity search)
    ↓
Grade retrieved chunks (sufficient / insufficient)
    ↓
Groq · LLaMA 3.3 70B → Generate structured report
    ↓
Streamlit UI → Display + Export
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| LLM | Groq · LLaMA 3.3 70B |
| Agent orchestration | LangGraph |
| Web search | Tavily API |
| Vector store | FAISS (Facebook AI Similarity Search) |
| Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| Frontend | Streamlit |
| PDF export | FPDF2 |
| Word export | python-docx |
| PDF parsing | PyMuPDF (fitz) |
| Environment | Python 3.10+, Jupyter Notebooks |

---

## 📁 Project Structure

```
Ai_Research_Agent/
│
├── src/                        # All source notebooks
│   ├── Search.ipynb            # Tavily search module
│   ├── Chunker.ipynb           # Text chunking module
│   ├── embedder.ipynb          # Embedding module
│   ├── indexer.ipynb           # FAISS indexing + retrieval
│   ├── generator.ipynb         # LLaMA report generator
│   ├── Pipeline.ipynb          # Full RAG pipeline
│   ├── Agent.ipynb             # LangGraph agent
│   └── app.py                  # Streamlit web application
│
├── test/                       # Test notebooks
│   ├── Test_Groq.ipynb         # Groq API verification
│   └── Test_Tavily.ipynb       # Tavily API verification
│
├── .env                        # API keys (never commit this)
├── .env.example                # Template for environment variables
├── .gitignore                  # Git ignore rules
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## ⚡ Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/your-username/Ai_Research_Agent.git
cd Ai_Research_Agent
```

### 2. Install dependencies

```bash
pip install streamlit langchain langgraph groq tavily-python faiss-cpu \
            sentence-transformers langchain-text-splitters python-dotenv \
            fpdf2 python-docx pymupdf
```

### 3. Set up API keys

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

Get your keys from:
- Groq: https://console.groq.com
- Tavily: https://tavily.com

### 4. Run the app

```bash
streamlit run src/app.py
```

Open `http://localhost:8501` in your browser.

---

## 🔬 Research Depth Modes

| Mode | Sources | Report Length | Max Searches |
|---|---|---|---|
| Quick | 3 | ~300 words | 1 |
| Standard | 5 | ~700 words | 3 |
| Deep Research | 10 | 1500+ words | 5 |

---

## 📊 Report Structure

Every generated report follows this 8-section structure:

1. **Executive Summary** — 100-150 word overview
2. **Architecture Overview** — Conceptual explanation of the topic
3. **Core Components** — Technical breakdown of key components
4. **End-to-End Workflow** — Step-by-step execution flow
5. **Advantages over Traditional Approaches** — Comparison table
6. **Challenges and Trade-offs** — Latency, cost, coordination issues
7. **Research Gaps** — Underexplored areas in current literature
8. **References** — All sources with full URLs

---

## 🔒 Security & Privacy

- API keys are stored in `.env` and never committed to version control
- `.gitignore` excludes all sensitive files
- No user data is stored or logged between sessions

---

## 📚 Academic Context

This project is developed as a Sem 7 UDP Major Project and serves as the experimental testbed for a research paper:

> **"Evaluating Agentic RAG Pipelines for Academic Research Assistance: A Comparative Study of Retrieval Quality, Hallucination Rate, and Report Coherence"**

The paper extends the work of **Gupta & Patel (2025)** — *"An Experimental Study of Trustworthy RAG Under Adversarial Attacks"* — by evaluating the same RAG architectural family under academic research quality metrics rather than security metrics.

---

## 👤 Author

**Hamza Shaikh**  

