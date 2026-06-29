"""
Web search tools using Tavily API.

Provides TavilySearch (web search) and TavilyExtract (deep content extraction)
as LangChain-compatible tools for the research agent.
"""

import os
from langchain_tavily import TavilySearch, TavilyExtract
from src.config import Config


def create_tavily_search_tool(max_results: int | None = None) -> TavilySearch:
    """
    Create a Tavily web search tool.

    Args:
        max_results: Maximum number of search results to return.
                    Defaults to Config.MAX_SEARCH_RESULTS.

    Returns:
        Configured TavilySearch tool instance.
    """
    os.environ["TAVILY_API_KEY"] = Config.TAVILY_API_KEY

    return TavilySearch(
        max_results=max_results or Config.MAX_SEARCH_RESULTS,
        topic="general",
        include_answer=True,
        include_raw_content=False,
    )


def create_tavily_extract_tool() -> TavilyExtract:
    """
    Create a Tavily content extraction tool.

    Extracts detailed content from specific URLs — useful when the agent
    finds a promising search result and needs deeper information.

    Returns:
        Configured TavilyExtract tool instance.
    """
    os.environ["TAVILY_API_KEY"] = Config.TAVILY_API_KEY

    return TavilyExtract()
