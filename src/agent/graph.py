"""
LangGraph StateGraph definition for the research agent.

Defines the complete agent graph with the ReAct loop:
  START → planner → researcher ⟷ reflector → synthesizer → END

The researcher ↔ reflector loop continues until:
  1. All sub-tasks are researched and quality is sufficient, OR
  2. Maximum iterations are reached.
"""

from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from src.agent.state import AgentState
from src.agent.nodes import (
    plan_research,
    execute_research,
    reflect_on_findings,
    synthesize_report,
)
from src.memory.memory_manager import MemoryManager
from src.config import Config


def _should_continue_research(state: AgentState) -> str:
    """
    Conditional edge: decide whether to continue researching or synthesize.

    Returns:
        "researcher" if more research is needed.
        "synthesizer" if research is sufficient.
    """
    if state.get("should_continue", False) and not state.get("report_generated", False):
        return "researcher"
    return "synthesizer"


def create_research_agent(
    memory_manager: MemoryManager | None = None,
    max_iterations: int | None = None,
):
    """
    Create and compile the research agent graph.

    Args:
        memory_manager: Optional MemoryManager for session persistence.
                       If None, a new one is created.
        max_iterations: Maximum research iterations. Defaults to Config.MAX_ITERATIONS.

    Returns:
        A compiled LangGraph runnable.
    """
    if memory_manager is None:
        memory_manager = MemoryManager()

    max_iter = max_iterations or Config.MAX_ITERATIONS

    # --------------------------------------------------------
    # Build the graph
    # --------------------------------------------------------
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("planner", plan_research)
    graph.add_node("researcher", execute_research)
    graph.add_node("reflector", reflect_on_findings)
    graph.add_node("synthesizer", synthesize_report)

    # Define edges
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "reflector")

    # Conditional edge: reflector decides to loop back or proceed
    graph.add_conditional_edges(
        "reflector",
        _should_continue_research,
        {
            "researcher": "researcher",
            "synthesizer": "synthesizer",
        },
    )

    graph.add_edge("synthesizer", END)

    # --------------------------------------------------------
    # Compile with memory checkpointer
    # --------------------------------------------------------
    checkpointer = memory_manager.get_checkpointer()
    compiled = graph.compile(checkpointer=checkpointer)

    return compiled


def run_research_agent(
    query: str,
    thread_id: str = "default",
    memory_manager: MemoryManager | None = None,
    max_iterations: int | None = None,
) -> dict:
    """
    Run the research agent on a query (synchronous convenience wrapper).

    Args:
        query: The research question to investigate.
        thread_id: Session ID for memory persistence.
        memory_manager: Optional MemoryManager instance.
        max_iterations: Maximum research iterations.

    Returns:
        The final agent state containing the report and all findings.
    """
    agent = create_research_agent(
        memory_manager=memory_manager,
        max_iterations=max_iterations,
    )

    initial_state = {
        "messages": [],
        "original_query": query,
        "research_plan": "",
        "sub_tasks": [],
        "current_subtask_index": 0,
        "findings": [],
        "iteration_count": 0,
        "max_iterations": max_iterations or Config.MAX_ITERATIONS,
        "should_continue": True,
        "report": "",
        "report_generated": False,
    }

    config = {"configurable": {"thread_id": thread_id}}

    # Run the graph
    final_state = agent.invoke(initial_state, config=config)

    return final_state


def stream_research_agent(
    query: str,
    thread_id: str = "default",
    memory_manager: MemoryManager | None = None,
    max_iterations: int | None = None,
):
    """
    Stream the research agent's execution, yielding updates at each node.

    This is used by the Streamlit UI to show real-time progress.

    Args:
        query: The research question to investigate.
        thread_id: Session ID for memory persistence.
        memory_manager: Optional MemoryManager instance.
        max_iterations: Maximum research iterations.

    Yields:
        Tuples of (node_name, state_update) at each step.
    """
    agent = create_research_agent(
        memory_manager=memory_manager,
        max_iterations=max_iterations,
    )

    initial_state = {
        "messages": [],
        "original_query": query,
        "research_plan": "",
        "sub_tasks": [],
        "current_subtask_index": 0,
        "findings": [],
        "iteration_count": 0,
        "max_iterations": max_iterations or Config.MAX_ITERATIONS,
        "should_continue": True,
        "report": "",
        "report_generated": False,
    }

    config = {"configurable": {"thread_id": thread_id}}

    # Stream updates from each node
    for event in agent.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, state_update in event.items():
            yield node_name, state_update
