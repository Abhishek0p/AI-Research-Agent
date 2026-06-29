"""
Knowledge retrieval tools — Wikipedia and Arxiv.

These complement Tavily search by providing access to
encyclopedic knowledge and academic papers.
"""

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import tool


def create_wikipedia_tool() -> WikipediaQueryRun:
    """
    Create a Wikipedia search tool.

    Returns summarized Wikipedia articles for factual, encyclopedic queries.
    Limited to 2 results and 2000 characters to keep context focused.

    Returns:
        Configured WikipediaQueryRun tool instance.
    """
    api_wrapper = WikipediaAPIWrapper(
        top_k_results=2,
        doc_content_chars_max=2000,
    )
    return WikipediaQueryRun(api_wrapper=api_wrapper)


@tool
def search_arxiv(query: str) -> str:
    """Search for academic papers on Arxiv. Use this for scientific or technical research topics.

    Args:
        query: The search query for finding academic papers.

    Returns:
        Summaries of relevant academic papers with titles and abstracts.
    """
    try:
        import arxiv

        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=3,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        results = []
        for paper in client.results(search):
            results.append(
                f"**{paper.title}**\n"
                f"Authors: {', '.join(a.name for a in paper.authors[:3])}\n"
                f"Published: {paper.published.strftime('%Y-%m-%d')}\n"
                f"Summary: {paper.summary[:500]}\n"
                f"URL: {paper.entry_id}\n"
            )

        if results:
            return "\n---\n".join(results)
        return "No relevant papers found on Arxiv for this query."

    except Exception as e:
        return f"Arxiv search error: {str(e)}"
