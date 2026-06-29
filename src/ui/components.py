"""
Reusable UI components for the Streamlit research agent app.

Provides styled display components for research progress,
reports, and session management.
"""

from __future__ import annotations

import streamlit as st


def render_header():
    """Render the application header with branding."""
    st.markdown(
        """
        <div style="text-align: center; padding: 1rem 0 2rem 0;">
            <h1 style="
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                font-size: 2.5rem;
                font-weight: 800;
                margin-bottom: 0.25rem;
            ">🔬 AI Research Agent</h1>
            <p style="color: #888; font-size: 1.1rem; margin-top: 0;">
                Autonomous multi-step research powered by LangGraph & Gemini
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_agent_step(node_name: str, content: str, step_num: int):
    """
    Render a single agent step in the chat interface.

    Args:
        node_name: Name of the graph node (planner, researcher, etc.)
        content: The content/output of this step.
        step_num: Sequential step number.
    """
    icons = {
        "planner": "📋",
        "researcher": "🔍",
        "reflector": "📊",
        "synthesizer": "📄",
    }
    labels = {
        "planner": "Planning Research",
        "researcher": "Researching",
        "reflector": "Evaluating Quality",
        "synthesizer": "Generating Report",
    }

    icon = icons.get(node_name, "⚙️")
    label = labels.get(node_name, node_name.title())

    with st.chat_message("assistant", avatar=icon):
        st.markdown(f"**Step {step_num} — {label}**")
        st.markdown(content)


def render_subtask_progress(sub_tasks: list, current_index: int):
    """
    Render a visual progress tracker for sub-tasks.

    Args:
        sub_tasks: List of SubTask dicts.
        current_index: Index of the current sub-task.
    """
    if not sub_tasks:
        return

    st.markdown("#### 📋 Research Progress")

    for i, task in enumerate(sub_tasks):
        status = task.get("status", "pending")
        if status == "completed":
            icon = "✅"
        elif i == current_index:
            icon = "🔄"
        else:
            icon = "⏳"

        st.markdown(f"{icon} **Task {task['id']}**: {task['query'][:80]}")

    completed = sum(1 for t in sub_tasks if t.get("status") == "completed")
    progress = completed / len(sub_tasks) if sub_tasks else 0
    st.progress(progress, text=f"{completed}/{len(sub_tasks)} sub-tasks completed")


def render_report_card(report: str):
    """
    Render the final research report in a styled card.

    Args:
        report: The markdown report content.
    """
    st.markdown("---")
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #667eea22 0%, #764ba222 100%);
            border: 1px solid #667eea44;
            border-radius: 12px;
            padding: 0.5rem 1rem;
            margin: 1rem 0;
        ">
            <h3 style="margin: 0;">📄 Research Report</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(report)


def render_sidebar():
    """Render the sidebar with settings and session info."""
    with st.sidebar:
        st.markdown("## ⚙️ Settings")

        max_iterations = st.slider(
            "Max Research Iterations",
            min_value=1,
            max_value=10,
            value=5,
            help="Maximum number of research cycles before generating the report.",
        )

        st.markdown("---")

        st.markdown("## 📊 Session Info")
        if "research_count" in st.session_state:
            st.metric("Queries Researched", st.session_state.research_count)
        else:
            st.metric("Queries Researched", 0)

        st.markdown("---")

        st.markdown("## 🧠 Memory")
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.research_count = 0
            st.rerun()

        st.markdown("---")
        st.markdown(
            """
            <div style="text-align: center; color: #666; font-size: 0.85rem;">
                <p>Built with LangGraph + Gemini 2.0</p>
                <p>🔗 Tavily • Wikipedia • Arxiv</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        return max_iterations


def render_example_queries():
    """Show example research queries for quick start."""
    st.markdown("#### 💡 Try these example queries:")

    examples = [
        "What are the latest breakthroughs in quantum computing and their implications?",
        "How is AI being used in drug discovery and what are the recent successes?",
        "What are the environmental impacts of large language models?",
        "Compare the economic policies of different countries on renewable energy adoption",
    ]

    cols = st.columns(2)
    for i, example in enumerate(examples):
        with cols[i % 2]:
            if st.button(
                example[:60] + "...",
                key=f"example_{i}",
                use_container_width=True,
            ):
                st.session_state.example_query = example
                st.rerun()
