"""
Memory management for the research agent.

Provides two layers of memory:
1. Short-term: SQLite checkpointer for session persistence (within a conversation)
2. Long-term: Conversation summarization for cross-session context

This enables the agent to maintain conversation context across multi-turn
interactions and track user preferences over time.
"""

from __future__ import annotations

import os
import json
from datetime import datetime

from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import Config


class MemoryManager:
    """
    Manages short-term and long-term memory for the research agent.

    Short-term memory uses LangGraph's SQLite checkpointer to persist
    conversation state within a session (thread).

    Long-term memory stores conversation summaries and user preferences
    in a JSON file, enabling cross-session context.
    """

    LONG_TERM_MEMORY_FILE = "checkpoints/long_term_memory.json"

    def __init__(self):
        """Initialize the memory manager."""
        Config.ensure_dirs()
        self._checkpointer = None
        self._long_term_memory = self._load_long_term_memory()

    def get_checkpointer(self) -> SqliteSaver:
        """
        Get or create the SQLite checkpointer for short-term memory.

        Returns:
            SqliteSaver instance for LangGraph graph compilation.
        """
        if self._checkpointer is None:
            import sqlite3
            self._conn = sqlite3.connect(Config.CHECKPOINT_DB_PATH, check_same_thread=False)
            self._checkpointer = SqliteSaver(self._conn)
            self._checkpointer.setup()
        return self._checkpointer

    # ----------------------------------------------------------------
    # Long-term memory: summaries & user preferences
    # ----------------------------------------------------------------

    def _load_long_term_memory(self) -> dict:
        """Load long-term memory from disk."""
        if os.path.exists(self.LONG_TERM_MEMORY_FILE):
            try:
                with open(self.LONG_TERM_MEMORY_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return {
            "conversation_summaries": [],
            "user_preferences": {
                "topics_of_interest": [],
                "preferred_detail_level": "detailed",
                "preferred_report_style": "academic",
            },
            "past_queries": [],
        }

    def _save_long_term_memory(self):
        """Persist long-term memory to disk."""
        Config.ensure_dirs()
        with open(self.LONG_TERM_MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(self._long_term_memory, f, indent=2, ensure_ascii=False)

    def add_conversation_summary(self, query: str, summary: str):
        """
        Store a conversation summary for future reference.

        Args:
            query: The original research query.
            summary: A brief summary of the research findings.
        """
        self._long_term_memory["conversation_summaries"].append({
            "query": query,
            "summary": summary,
            "timestamp": datetime.now().isoformat(),
        })
        # Keep only last 50 summaries
        self._long_term_memory["conversation_summaries"] = \
            self._long_term_memory["conversation_summaries"][-50:]

        if query not in self._long_term_memory["past_queries"]:
            self._long_term_memory["past_queries"].append(query)
            self._long_term_memory["past_queries"] = \
                self._long_term_memory["past_queries"][-100:]

        self._save_long_term_memory()

    def update_user_preferences(self, **kwargs):
        """
        Update user preferences.

        Args:
            **kwargs: Key-value pairs to update (e.g., preferred_detail_level="brief").
        """
        self._long_term_memory["user_preferences"].update(kwargs)
        self._save_long_term_memory()

    def get_user_preferences(self) -> dict:
        """Get current user preferences."""
        return self._long_term_memory["user_preferences"]

    def get_relevant_context(self, query: str) -> str:
        """
        Retrieve relevant past context for a new query.

        Uses a simple keyword matching approach to find related
        past conversations and user preferences.

        Args:
            query: The new research query.

        Returns:
            A formatted string with relevant context, or empty string.
        """
        context_parts = []
        query_lower = query.lower()

        # Check past conversation summaries for relevance
        relevant_summaries = []
        for entry in self._long_term_memory["conversation_summaries"][-10:]:
            past_query = entry["query"].lower()
            # Simple keyword overlap check
            query_words = set(query_lower.split())
            past_words = set(past_query.split())
            overlap = query_words & past_words - {"the", "a", "an", "is", "are", "what", "how"}
            if len(overlap) >= 2:
                relevant_summaries.append(entry)

        if relevant_summaries:
            context_parts.append("## Relevant Past Research")
            for entry in relevant_summaries[-3:]:
                context_parts.append(f"- **{entry['query']}**: {entry['summary'][:200]}")

        # Include user preferences
        prefs = self._long_term_memory["user_preferences"]
        if prefs.get("topics_of_interest"):
            context_parts.append(
                f"\n## User Preferences\n"
                f"- Topics of interest: {', '.join(prefs['topics_of_interest'])}\n"
                f"- Preferred detail level: {prefs.get('preferred_detail_level', 'detailed')}"
            )

        return "\n".join(context_parts)

    async def summarize_conversation(self, messages: list, llm=None) -> str:
        """
        Generate a summary of the current conversation for long-term storage.

        Args:
            messages: List of conversation messages.
            llm: LLM instance to use for summarization. Creates one if not provided.

        Returns:
            A concise summary of the conversation.
        """
        if not messages:
            return ""

        if llm is None:
            llm = ChatGoogleGenerativeAI(
                model=Config.GEMINI_MODEL,
                google_api_key=Config.GEMINI_API_KEY,
                temperature=0,
            )

        # Extract text content from messages
        message_texts = []
        for msg in messages[-20:]:  # Last 20 messages
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            content = msg.content if hasattr(msg, "content") else str(msg)
            message_texts.append(f"{role}: {content[:300]}")

        conversation_text = "\n".join(message_texts)

        summary_prompt = [
            SystemMessage(content=(
                "Summarize this research conversation in 2-3 sentences. "
                "Focus on: what was researched, key findings, and any conclusions."
            )),
            HumanMessage(content=conversation_text),
        ]

        response = await llm.ainvoke(summary_prompt)
        return response.content
