# Autonomous AI Research Agent — Implementation Plan

## Overview

Build a **production-grade, multi-step autonomous AI research agent** using **LangGraph** (modern LangChain agent framework), **Gemini 2.0 Flash**, **Tavily Search**, and **Streamlit** for the UI. The agent will decompose complex research queries into sub-tasks, iteratively gather information via web search and document extraction, maintain conversation memory, and synthesize structured research reports.

> [!IMPORTANT]
> **Requirements from you before I start building:**
> 1. **Gemini API Key** — Get one free at [Google AI Studio](https://aistudio.google.com/apikey)
> 2. **Tavily API Key** — Get one free at [tavily.com](https://tavily.com) (1,000 free searches/month)
> 3. **Python 3.11+** installed on your system
>
> Please confirm you have these (or will get them), and I'll proceed with the build.

---

## Resume Bullet Points (What We're Building)

| Bullet Point | What We'll Implement |
|---|---|
| Multi-step autonomous AI agent with tool-use | LangGraph `StateGraph` with ReAct loop, Tavily Search, Tavily Extract, Wikipedia, and Arxiv tools |
| ReAct (Reasoning + Acting) loop | Custom LangGraph graph with `plan → research → synthesize → reflect → report` nodes |
| Memory module for multi-turn context | Short-term (checkpointer) + Long-term (summary buffer) memory with user preference tracking |
| Benchmarked on 50 research tasks | Automated evaluation suite with LLM-as-Judge scoring, comparing agent vs baseline single-prompt |

---

## 🚀 Enhancements Beyond the Resume Description (To Stand Out)

These upgrades will make your project **significantly stronger** than what's described:

| Enhancement | Why It Helps |
|---|---|
| **Streamlit Chat UI** with real-time streaming | Shows you can build end-to-end products, not just backend scripts |
| **Multi-source tools** (Tavily + Wikipedia + Arxiv) | Demonstrates breadth of tool integration beyond a single API |
| **Structured Pydantic output** with report export (Markdown/PDF) | Shows you understand structured generation and real deliverables |
| **Sub-task decomposition graph** (visible in UI) | Makes the ReAct loop *visible* — great for demos and interviews |
| **Evaluation dashboard** with metrics & charts | Quantitative proof of the 40% improvement claim |
| **Docker support** | Shows deployment readiness |
| **Comprehensive README** with architecture diagram | Professional open-source project presentation |

---

## Proposed Architecture

```mermaid
graph TD
    A["User Query (Streamlit UI)"] --> B["Query Planner Node"]
    B --> C["Sub-task Decomposition"]
    C --> D["Research Node (Loop)"]
    D --> E{"Tools"}
    E --> F["Tavily Search"]
    E --> G["Tavily Extract"]
    E --> H["Wikipedia"]
    E --> I["Arxiv"]
    D --> J["Reflection Node"]
    J -->|"Need more info"| D
    J -->|"Sufficient"| K["Synthesis Node"]
    K --> L["Structured Report (Pydantic)"]
    L --> M["Report Display + Export"]
    
    N["Memory Layer"] -.-> B
    N -.-> D
    N -.-> K
    
    style A fill:#667eea,color:#fff
    style L fill:#764ba2,color:#fff
    style N fill:#f093fb,color:#fff
```

---

## Proposed Changes

### 1. Project Foundation

#### [NEW] [requirements.txt](file:///c:/projects/AI-research-agent/requirements.txt)
- All Python dependencies pinned to stable versions

#### [NEW] [.env.example](file:///c:/projects/AI-research-agent/.env.example)
- Template for API keys (GEMINI_API_KEY, TAVILY_API_KEY)

#### [NEW] [pyproject.toml](file:///c:/projects/AI-research-agent/pyproject.toml)
- Project metadata, Python version constraints

#### [NEW] [.gitignore](file:///c:/projects/AI-research-agent/.gitignore)
- Standard Python gitignore + .env exclusion

#### [NEW] [Dockerfile](file:///c:/projects/AI-research-agent/Dockerfile)
- Docker containerization for easy deployment

---

### 2. Core Agent Engine (`src/agent/`)

#### [NEW] [state.py](file:///c:/projects/AI-research-agent/src/agent/state.py)
- `AgentState` TypedDict defining the graph state schema
- Fields: `messages`, `research_plan`, `sub_tasks`, `findings`, `current_subtask`, `report`, `iteration_count`

#### [NEW] [graph.py](file:///c:/projects/AI-research-agent/src/agent/graph.py)
- Main `StateGraph` definition with the ReAct loop
- Nodes: `planner`, `researcher`, `reflector`, `synthesizer`
- Conditional edges for the iterative research loop
- Maximum iteration guard (prevent infinite loops)

#### [NEW] [nodes.py](file:///c:/projects/AI-research-agent/src/agent/nodes.py)
- Implementation of each graph node:
  - `plan_research()` — Decomposes query into sub-tasks
  - `execute_research()` — Calls tools for current sub-task
  - `reflect_on_findings()` — Evaluates if enough info gathered
  - `synthesize_report()` — Generates structured report from findings

#### [NEW] [prompts.py](file:///c:/projects/AI-research-agent/src/agent/prompts.py)
- All system prompts as constants (planner, researcher, reflector, synthesizer)
- Engineered for Gemini 2.0 Flash's strengths

---

### 3. Tools (`src/tools/`)

#### [NEW] [search_tools.py](file:///c:/projects/AI-research-agent/src/tools/search_tools.py)
- `TavilySearch` wrapper (web search with max_results control)
- `TavilyExtract` wrapper (deep content extraction from URLs)

#### [NEW] [knowledge_tools.py](file:///c:/projects/AI-research-agent/src/tools/knowledge_tools.py)
- Wikipedia search tool
- Arxiv paper search tool

---

### 4. Memory System (`src/memory/`)

#### [NEW] [memory_manager.py](file:///c:/projects/AI-research-agent/src/memory/memory_manager.py)
- Short-term memory via SQLite checkpointer (session persistence)
- Long-term memory with conversation summarization
- User preference tracking (topics of interest, preferred detail level)

---

### 5. Structured Output (`src/models/`)

#### [NEW] [schemas.py](file:///c:/projects/AI-research-agent/src/models/schemas.py)
- Pydantic models for:
  - `ResearchPlan` — decomposed sub-tasks
  - `ResearchFinding` — individual finding with source citation
  - `ResearchReport` — full structured report (title, summary, key_findings, detailed_sections, sources, confidence_score)

#### [NEW] [report_generator.py](file:///c:/projects/AI-research-agent/src/models/report_generator.py)
- Markdown report renderer
- PDF export (via markdown2 + pdfkit or reportlab)

---

### 6. Streamlit UI (`src/ui/`)

#### [NEW] [app.py](file:///c:/projects/AI-research-agent/src/ui/app.py)
- Main Streamlit application
- Chat interface with `st.chat_message` / `st.chat_input`
- Real-time streaming of agent reasoning steps
- Sidebar: session management, memory controls, export options
- Visual display of sub-task progress and tool calls

#### [NEW] [components.py](file:///c:/projects/AI-research-agent/src/ui/components.py)
- Reusable UI components (report card, source citation, progress tracker)

---

### 7. Evaluation & Benchmarking (`evaluation/`)

#### [NEW] [benchmark_tasks.json](file:///c:/projects/AI-research-agent/evaluation/benchmark_tasks.json)
- 50 curated research tasks across domains (tech, science, history, current events, etc.)
- Each task has: query, expected_topics, difficulty_level

#### [NEW] [evaluator.py](file:///c:/projects/AI-research-agent/evaluation/evaluator.py)
- `BaselineEvaluator` — Single-prompt LLM call (no tools, no reasoning)
- `AgentEvaluator` — Full agent pipeline
- Metrics: factual_completeness, source_count, task_success, response_quality
- LLM-as-Judge scoring with structured rubric

#### [NEW] [run_benchmark.py](file:///c:/projects/AI-research-agent/evaluation/run_benchmark.py)
- Script to run the full benchmark suite
- Outputs results to `evaluation/results/`
- Generates comparison charts (matplotlib)

---

### 8. Entry Points

#### [NEW] [main.py](file:///c:/projects/AI-research-agent/main.py)
- CLI entry point for running the agent without UI

#### [NEW] [run_app.py](file:///c:/projects/AI-research-agent/run_app.py)
- Streamlit app launcher

---

### 9. Documentation

#### [NEW] [README.md](file:///c:/projects/AI-research-agent/README.md)
- Professional README with:
  - Project overview and motivation
  - Architecture diagram (Mermaid)
  - Setup instructions
  - Usage examples with screenshots
  - Benchmark results summary
  - Tech stack badges

---

## File Structure

```
AI-research-agent/
├── main.py                     # CLI entry point
├── run_app.py                  # Streamlit launcher
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── Dockerfile
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── config.py               # Configuration & env loading
│   │
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── state.py            # AgentState TypedDict
│   │   ├── graph.py            # LangGraph StateGraph
│   │   ├── nodes.py            # Node implementations
│   │   └── prompts.py          # System prompts
│   │
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── search_tools.py     # Tavily Search & Extract
│   │   └── knowledge_tools.py  # Wikipedia & Arxiv
│   │
│   ├── memory/
│   │   ├── __init__.py
│   │   └── memory_manager.py   # Memory management
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── schemas.py          # Pydantic output models
│   │   └── report_generator.py # Report rendering
│   │
│   └── ui/
│       ├── __init__.py
│       ├── app.py              # Streamlit main app
│       └── components.py       # UI components
│
└── evaluation/
    ├── __init__.py
    ├── benchmark_tasks.json    # 50 research tasks
    ├── evaluator.py            # Evaluation logic
    ├── run_benchmark.py        # Benchmark runner
    └── results/                # Output directory
```

---

## Verification Plan

### Automated Tests
```bash
# 1. Verify all imports and dependencies
python -c "from src.agent.graph import create_research_agent; print('Agent OK')"

# 2. Run the agent on a sample query (CLI mode)
python main.py --query "What are the latest advances in quantum computing?"

# 3. Launch the Streamlit UI
streamlit run run_app.py

# 4. Run the benchmark suite (requires API keys)
python evaluation/run_benchmark.py --num-tasks 5  # Quick test with 5 tasks
```

### Manual Verification
- Verify the Streamlit UI renders correctly with chat interface
- Test multi-turn conversation (memory persistence)
- Test report export (Markdown download)
- Verify benchmark generates comparison charts
- Review README renders correctly on GitHub
