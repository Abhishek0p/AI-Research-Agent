"""
Agent state definition for the LangGraph research agent.

Defines the TypedDict that flows through the graph, carrying all
intermediate data between nodes (planner → researcher → reflector → synthesizer).
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class SubTask(TypedDict):
    """A single research sub-task decomposed from the main query."""
    id: int
    query: str
    status: str  # "pending", "in_progress", "completed"
    findings: str


class AgentState(TypedDict):
    """
    The state schema for the research agent graph.

    This state flows through every node in the graph and accumulates
    research data as the agent progresses through its ReAct loop.
    """

    # Core message history (managed by LangGraph's add_messages reducer)
    messages: Annotated[list[BaseMessage], add_messages]

    # The original user query
    original_query: str

    # Research planning
    research_plan: str
    sub_tasks: list[SubTask]
    current_subtask_index: int

    # Research findings accumulated across iterations
    findings: Annotated[list[str], operator.add]

    # Reflection & iteration control
    iteration_count: int
    max_iterations: int
    should_continue: bool

    # Final output
    report: str
    report_generated: bool
