"""
Node implementations for the research agent graph.

Each function is a node in the LangGraph StateGraph. Nodes transform
the AgentState as data flows through the ReAct loop:
  plan_research → execute_research → reflect_on_findings → synthesize_report
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

from src.agent.state import AgentState, SubTask
from src.agent.prompts import (
    PLANNER_PROMPT,
    RESEARCHER_PROMPT,
    REFLECTOR_PROMPT,
    SYNTHESIZER_PROMPT,
)
from src.config import Config
from src.tools.search_tools import create_tavily_search_tool, create_tavily_extract_tool
from src.tools.knowledge_tools import create_wikipedia_tool, search_arxiv


def _extract_text(content) -> str:
    """Helper to extract string content from LLM response which may be a list of blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                text_parts.append(block["text"])
            else:
                text_parts.append(str(block))
        return " ".join(text_parts)
    return str(content)


def _get_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Create a Gemini LLM instance."""
    return ChatGoogleGenerativeAI(
        model=Config.GEMINI_MODEL,
        google_api_key=Config.GEMINI_API_KEY,
        temperature=temperature,
    )


def _get_tools() -> list:
    """Create all research tools."""
    tools = [create_tavily_search_tool()]
    try:
        tools.append(create_tavily_extract_tool())
    except Exception:
        pass  # Extract may not be available on free tier
    tools.append(create_wikipedia_tool())
    tools.append(search_arxiv)
    return tools


# ----------------------------------------------------------------
# Node 1: Research Planner
# ----------------------------------------------------------------

def plan_research(state: AgentState) -> dict:
    """
    Decompose the user's query into actionable sub-tasks.

    Takes the original query and produces a research plan with
    3-5 ordered sub-tasks. This is the first node in the graph.
    """
    llm = _get_llm()
    query = state["original_query"]

    # Include any relevant long-term memory context
    messages = [
        SystemMessage(content=PLANNER_PROMPT),
        HumanMessage(content=query),
    ]

    response = llm.invoke(messages)
    plan_text = _extract_text(response.content)

    # Parse the plan into sub-tasks
    sub_tasks = _parse_sub_tasks(plan_text)

    return {
        "research_plan": plan_text,
        "sub_tasks": sub_tasks,
        "current_subtask_index": 0,
        "iteration_count": 0,
        "should_continue": True,
        "report_generated": False,
        "messages": [
            AIMessage(content=f"📋 **Research Plan Created**\n\n{plan_text}")
        ],
    }


def _parse_sub_tasks(plan_text: str) -> list[SubTask]:
    """Parse numbered sub-tasks from the planner's output."""
    sub_tasks = []
    lines = plan_text.strip().split("\n")
    task_id = 0

    for line in lines:
        line = line.strip()
        # Match lines that start with a number followed by a period or parenthesis
        if line and len(line) > 3:
            # Check for patterns like "1.", "1)", "1:", or "- "
            starts_with_number = False
            for prefix in ["1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9."]:
                if line.startswith(prefix):
                    starts_with_number = True
                    line = line[2:].strip()
                    break

            if starts_with_number:
                task_id += 1
                sub_tasks.append(SubTask(
                    id=task_id,
                    query=line,
                    status="pending",
                    findings="",
                ))

    # Fallback: if parsing fails, treat the whole plan as one task
    if not sub_tasks:
        sub_tasks.append(SubTask(
            id=1,
            query=plan_text[:200],
            status="pending",
            findings="",
        ))

    return sub_tasks


# ----------------------------------------------------------------
# Node 2: Research Executor (with tool access)
# ----------------------------------------------------------------

def execute_research(state: AgentState) -> dict:
    """
    Execute research for the current sub-task using available tools.

    This node has access to Tavily Search, Tavily Extract, Wikipedia,
    and Arxiv. It uses a ReAct sub-agent to iteratively search and
    gather information for the current sub-task.
    """
    llm = _get_llm()
    tools = _get_tools()
    sub_tasks = state["sub_tasks"]
    current_idx = state["current_subtask_index"]

    if current_idx >= len(sub_tasks):
        return {"should_continue": False}

    current_task = sub_tasks[current_idx]

    # Build context from previous findings
    context = ""
    if state.get("findings"):
        context = "\n\n".join(state["findings"][-3:])  # Last 3 findings for context

    # Create a ReAct sub-agent for the research task
    researcher = create_react_agent(llm, tools)

    research_prompt = RESEARCHER_PROMPT.format(
        subtask=current_task["query"],
        context=context if context else "No previous findings yet.",
    )

    result = researcher.invoke({
        "messages": [HumanMessage(content=research_prompt)]
    })

    # Extract the final response from the sub-agent
    research_output = _extract_text(result["messages"][-1].content)

    # Update sub-task status
    updated_tasks = list(sub_tasks)
    updated_tasks[current_idx] = SubTask(
        id=current_task["id"],
        query=current_task["query"],
        status="completed",
        findings=research_output[:2000],  # Limit finding size
    )

    return {
        "sub_tasks": updated_tasks,
        "current_subtask_index": current_idx + 1,
        "iteration_count": state["iteration_count"] + 1,
        "findings": [
            f"### Sub-task {current_task['id']}: {current_task['query']}\n\n{research_output}"
        ],
        "messages": [
            AIMessage(content=(
                f"🔍 **Researching ({current_idx + 1}/{len(sub_tasks)})**: "
                f"{current_task['query']}\n\n"
                f"{research_output[:500]}..."
            ))
        ],
    }


# ----------------------------------------------------------------
# Node 3: Reflection & Quality Check
# ----------------------------------------------------------------

def reflect_on_findings(state: AgentState) -> dict:
    """
    Evaluate whether gathered research is sufficient.

    Reviews all findings against the original query and research plan.
    Decides whether to continue researching or proceed to synthesis.
    """
    llm = _get_llm()

    # Check iteration limits
    if state["iteration_count"] >= state["max_iterations"]:
        return {
            "should_continue": False,
            "messages": [
                AIMessage(content="⚠️ **Max iterations reached** — proceeding to synthesis.")
            ],
        }

    # Check if all sub-tasks are done
    all_done = state["current_subtask_index"] >= len(state["sub_tasks"])

    if not all_done:
        # Still have sub-tasks to process
        return {
            "should_continue": True,
            "messages": [
                AIMessage(content=(
                    f"📊 **Progress**: {state['current_subtask_index']}/{len(state['sub_tasks'])} "
                    f"sub-tasks completed. Continuing research..."
                ))
            ],
        }

    # All sub-tasks done — evaluate quality
    findings_text = "\n\n".join(state.get("findings", []))

    reflection_prompt = REFLECTOR_PROMPT.format(
        original_query=state["original_query"],
        research_plan=state["research_plan"],
        findings=findings_text[:6000],  # Limit to avoid token overflow
    )

    messages = [HumanMessage(content=reflection_prompt)]
    response = llm.invoke(messages)
    reflection = _extract_text(response.content)

    # Parse the decision
    needs_more = "NEEDS_MORE_RESEARCH" in reflection.upper()

    if needs_more and state["iteration_count"] < state["max_iterations"] - 1:
        # Reset to re-research with refined focus
        return {
            "should_continue": True,
            "current_subtask_index": 0,  # Re-do tasks with new context
            "messages": [
                AIMessage(content=f"🔄 **Reflection**: More research needed.\n\n{reflection[:300]}")
            ],
        }

    return {
        "should_continue": False,
        "messages": [
            AIMessage(content=f"✅ **Research sufficient** — generating report.\n\n{reflection[:300]}")
        ],
    }


# ----------------------------------------------------------------
# Node 4: Report Synthesizer
# ----------------------------------------------------------------

def synthesize_report(state: AgentState) -> dict:
    """
    Synthesize all findings into a comprehensive research report.

    Takes all accumulated findings and generates a structured,
    well-formatted research report in markdown.
    """
    llm = _get_llm(temperature=0.3)  # Slightly higher temp for creative writing

    findings_text = "\n\n".join(state.get("findings", []))

    synthesis_prompt = SYNTHESIZER_PROMPT.format(
        original_query=state["original_query"],
        findings=findings_text[:8000],  # Generous limit for synthesis
    )

    messages = [HumanMessage(content=synthesis_prompt)]
    response = llm.invoke(messages)
    report = _extract_text(response.content)

    return {
        "report": report,
        "report_generated": True,
        "messages": [
            AIMessage(content=f"📄 **Research Report Generated**\n\n{report}")
        ],
    }
