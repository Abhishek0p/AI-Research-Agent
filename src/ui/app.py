"""
Main Streamlit application for the AI Research Agent.

Provides an interactive chat interface where users can submit
research queries and watch the agent work through its ReAct loop
in real-time with streaming updates.
"""

from __future__ import annotations

import uuid
import streamlit as st

# Must be the first Streamlit command
st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.config import Config
from src.agent.graph import stream_research_agent
from src.memory.memory_manager import MemoryManager
from src.models.report_generator import save_report
from src.ui.components import (
    render_header,
    render_agent_step,
    render_subtask_progress,
    render_report_card,
    render_sidebar,
    render_example_queries,
)


# ----------------------------------------------------------------
# Custom CSS for premium look
# ----------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global font */
    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        max-width: 900px;
    }

    /* Chat message styling */
    .stChatMessage {
        border-radius: 12px;
        margin-bottom: 0.5rem;
    }

    /* Input styling */
    .stChatInput > div {
        border-radius: 12px;
        border: 2px solid #667eea44;
    }
    .stChatInput > div:focus-within {
        border-color: #667eea;
        box-shadow: 0 0 0 3px #667eea22;
    }

    /* Button styling */
    .stButton > button {
        border-radius: 8px;
        border: 1px solid #667eea44;
        background: linear-gradient(135deg, #667eea11 0%, #764ba211 100%);
        transition: all 0.2s ease;
        font-size: 0.85rem;
        padding: 0.4rem 0.8rem;
    }
    .stButton > button:hover {
        border-color: #667eea;
        background: linear-gradient(135deg, #667eea22 0%, #764ba222 100%);
        transform: translateY(-1px);
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0e1117 0%, #1a1f2e 100%);
    }

    /* Progress bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2);
    }

    /* Expander */
    .streamlit-expanderHeader {
        border-radius: 8px;
    }

    /* Metric styling */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #667eea11 0%, #764ba211 100%);
        border: 1px solid #667eea22;
        padding: 1rem;
        border-radius: 12px;
    }

    /* Spinner */
    .stSpinner > div {
        border-top-color: #667eea !important;
    }

    /* Download button */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
    }
    .stDownloadButton > button:hover {
        background: linear-gradient(135deg, #5a6fd6 0%, #6a4294 100%);
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------
# Initialize session state
# ----------------------------------------------------------------
def init_session_state():
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "research_count" not in st.session_state:
        st.session_state.research_count = 0
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "memory_manager" not in st.session_state:
        st.session_state.memory_manager = MemoryManager()
    if "current_report" not in st.session_state:
        st.session_state.current_report = None


# ----------------------------------------------------------------
# Main App
# ----------------------------------------------------------------
def main():
    """Main Streamlit application entry point."""
    init_session_state()

    # Validate config
    errors = Config.validate()
    if errors:
        st.error("⚠️ **Configuration Error**")
        for err in errors:
            st.error(err)
        st.info("Create a `.env` file from `.env.example` and add your API keys.")
        st.stop()

    # Render header
    render_header()

    # Render sidebar and get settings
    max_iterations = render_sidebar()

    # Show example queries if no messages yet
    if not st.session_state.messages:
        render_example_queries()

    # Display chat history
    for msg in st.session_state.messages:
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            with st.chat_message("user"):
                st.markdown(content)
        elif role == "step":
            render_agent_step(
                msg.get("node", "agent"),
                content,
                msg.get("step_num", 0),
            )
        elif role == "report":
            render_report_card(content)
        else:
            with st.chat_message("assistant"):
                st.markdown(content)

    # Check for example query selection
    user_query = None
    if "example_query" in st.session_state:
        user_query = st.session_state.example_query
        del st.session_state.example_query

    # Chat input
    if prompt := st.chat_input("Enter your research question..."):
        user_query = prompt

    # Process query
    if user_query:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Run the research agent with streaming
        step_num = 0
        final_report = None

        with st.status("🔬 **Researching...**", expanded=True) as status:
            try:
                for node_name, state_update in stream_research_agent(
                    query=user_query,
                    thread_id=st.session_state.thread_id,
                    memory_manager=st.session_state.memory_manager,
                    max_iterations=max_iterations,
                ):
                    step_num += 1

                    # Extract message content from the state update
                    messages = state_update.get("messages", [])
                    content = ""
                    if messages:
                        last_msg = messages[-1]
                        content = (
                            last_msg.content
                            if hasattr(last_msg, "content")
                            else str(last_msg)
                        )

                    if content:
                        st.markdown(f"**Step {step_num} — {node_name.title()}**")
                        st.markdown(content[:1000])
                        st.markdown("---")

                        # Store step in history
                        st.session_state.messages.append({
                            "role": "step",
                            "content": content,
                            "node": node_name,
                            "step_num": step_num,
                        })

                    # Show sub-task progress if available
                    if "sub_tasks" in state_update:
                        render_subtask_progress(
                            state_update["sub_tasks"],
                            state_update.get("current_subtask_index", 0),
                        )

                    # Capture the final report
                    if state_update.get("report_generated"):
                        final_report = state_update.get("report", "")

                status.update(label="✅ **Research Complete!**", state="complete")

            except Exception as e:
                status.update(label="❌ **Error**", state="error")
                st.error(f"An error occurred: {str(e)}")
                return

        # Display the final report
        if final_report:
            render_report_card(final_report)
            st.session_state.messages.append({
                "role": "report",
                "content": final_report,
            })
            st.session_state.current_report = final_report
            st.session_state.research_count = (
                st.session_state.get("research_count", 0) + 1
            )

            # Save report and offer download
            col1, col2 = st.columns(2)
            with col1:
                filepath = save_report(final_report, user_query)
                st.success(f"📁 Report saved to `{filepath}`")
            with col2:
                st.download_button(
                    label="📥 Download Report",
                    data=final_report,
                    file_name="research_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

            # Store summary in long-term memory
            summary = final_report[:200] if final_report else ""
            st.session_state.memory_manager.add_conversation_summary(
                user_query, summary
            )


if __name__ == "__main__":
    main()
