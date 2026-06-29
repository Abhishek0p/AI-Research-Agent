"""
Evaluation framework for benchmarking the research agent.

Compares the autonomous agent (multi-step ReAct with tools) against
a baseline single-prompt LLM call to quantify improvement in:
  - Factual completeness (topic coverage)
  - Source count
  - Response quality (LLM-as-Judge)
  - Task success rate
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import Config
from src.agent.graph import run_research_agent
from src.memory.memory_manager import MemoryManager


@dataclass
class EvaluationResult:
    """Result of evaluating a single research task."""

    task_id: int
    query: str
    domain: str
    difficulty: str
    expected_topics: list[str]

    # Agent results
    agent_response: str = ""
    agent_topic_coverage: float = 0.0
    agent_source_count: int = 0
    agent_quality_score: float = 0.0
    agent_success: bool = False
    agent_time_seconds: float = 0.0

    # Baseline results
    baseline_response: str = ""
    baseline_topic_coverage: float = 0.0
    baseline_source_count: int = 0
    baseline_quality_score: float = 0.0
    baseline_success: bool = False
    baseline_time_seconds: float = 0.0

    # Computed improvements
    topic_coverage_improvement: float = 0.0
    quality_improvement: float = 0.0


@dataclass
class BenchmarkSummary:
    """Aggregated benchmark results."""

    total_tasks: int = 0
    agent_avg_topic_coverage: float = 0.0
    baseline_avg_topic_coverage: float = 0.0
    agent_avg_quality: float = 0.0
    baseline_avg_quality: float = 0.0
    agent_success_rate: float = 0.0
    baseline_success_rate: float = 0.0
    agent_avg_sources: float = 0.0
    baseline_avg_sources: float = 0.0
    overall_improvement: float = 0.0
    results: list[dict] = field(default_factory=list)


class BaselineEvaluator:
    """
    Single-prompt baseline evaluator.

    Sends the research query directly to the LLM without any tools,
    reasoning loop, or sub-task decomposition. This represents the
    naive approach that the agent aims to outperform.
    """

    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=Config.GEMINI_MODEL,
            google_api_key=Config.GEMINI_API_KEY,
            temperature=0,
        )

    def evaluate(self, query: str) -> str:
        """Run a single-prompt research query and return the response."""
        messages = [
            SystemMessage(content=(
                "You are a research assistant. Answer the following research question "
                "as thoroughly as possible. Include specific facts, data points, and "
                "cite sources where possible."
            )),
            HumanMessage(content=query),
        ]

        response = self.llm.invoke(messages)
        return response.content


class AgentEvaluator:
    """
    Full agent pipeline evaluator.

    Runs the complete ReAct agent with tools, sub-task decomposition,
    and iterative research to generate a comprehensive report.
    """

    def __init__(self, max_iterations: int = 3):
        self.max_iterations = max_iterations
        self.memory_manager = MemoryManager()

    def evaluate(self, query: str, task_id: int) -> str:
        """Run the full agent pipeline and return the report."""
        thread_id = f"benchmark-{task_id}"

        result = run_research_agent(
            query=query,
            thread_id=thread_id,
            memory_manager=self.memory_manager,
            max_iterations=self.max_iterations,
        )

        return result.get("report", "")


class QualityJudge:
    """
    LLM-as-Judge for evaluating response quality.

    Uses a structured rubric to score research responses on
    multiple dimensions and returns a normalized score.
    """

    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=Config.GEMINI_MODEL,
            google_api_key=Config.GEMINI_API_KEY,
            temperature=0,
        )

    def score_response(self, query: str, response: str, expected_topics: list[str]) -> dict:
        """
        Score a research response using an LLM judge.

        Returns:
            Dict with scores for completeness, accuracy, depth, structure,
            overall quality (0-10 scale), and topic coverage (0-1).
        """
        prompt = f"""You are an expert evaluator of research quality. Score the following \
research response on a scale of 0-10 for each criterion.

## Research Query
{query}

## Expected Topics to Cover
{', '.join(expected_topics)}

## Response to Evaluate
{response[:4000]}

## Scoring Criteria
Rate each criterion from 0-10:
1. **Completeness**: Does it cover all expected topics? (0 = none, 10 = all)
2. **Accuracy**: Are the facts correct and well-supported? (0 = many errors, 10 = all accurate)
3. **Depth**: How detailed and insightful is the analysis? (0 = superficial, 10 = expert-level)
4. **Structure**: Is it well-organized and readable? (0 = chaotic, 10 = perfectly structured)
5. **Sources**: Does it cite specific sources, data, or experts? (0 = none, 10 = extensively cited)

## Output Format
Return ONLY a JSON object with these exact keys:
{{"completeness": <score>, "accuracy": <score>, "depth": <score>, "structure": <score>, "sources": <score>}}
"""

        messages = [HumanMessage(content=prompt)]
        response_text = self.llm.invoke(messages).content

        # Parse the JSON response
        try:
            # Extract JSON from the response
            json_start = response_text.find("{")
            json_end = response_text.rfind("}") + 1
            if json_start != -1 and json_end > json_start:
                scores = json.loads(response_text[json_start:json_end])
            else:
                scores = {"completeness": 5, "accuracy": 5, "depth": 5, "structure": 5, "sources": 5}
        except json.JSONDecodeError:
            scores = {"completeness": 5, "accuracy": 5, "depth": 5, "structure": 5, "sources": 5}

        # Calculate overall quality score (weighted average)
        weights = {
            "completeness": 0.25,
            "accuracy": 0.25,
            "depth": 0.20,
            "structure": 0.15,
            "sources": 0.15,
        }

        overall = sum(
            scores.get(k, 5) * w for k, w in weights.items()
        )

        scores["overall"] = round(overall, 2)
        return scores

    def compute_topic_coverage(self, response: str, expected_topics: list[str]) -> float:
        """
        Compute what fraction of expected topics are covered in the response.

        Uses simple keyword matching as a fast heuristic.
        """
        if not expected_topics:
            return 1.0

        response_lower = response.lower()
        covered = sum(
            1 for topic in expected_topics
            if any(word in response_lower for word in topic.lower().split())
        )

        return covered / len(expected_topics)


def run_evaluation(
    tasks: list[dict],
    max_agent_iterations: int = 3,
    verbose: bool = True,
) -> BenchmarkSummary:
    """
    Run the full benchmark evaluation on a set of tasks.

    Compares agent vs baseline on each task and computes aggregate metrics.

    Args:
        tasks: List of task dicts from benchmark_tasks.json.
        max_agent_iterations: Max iterations for the agent.
        verbose: Whether to print progress.

    Returns:
        BenchmarkSummary with all results.
    """
    baseline_eval = BaselineEvaluator()
    agent_eval = AgentEvaluator(max_iterations=max_agent_iterations)
    judge = QualityJudge()

    results = []

    for i, task in enumerate(tasks):
        if verbose:
            print(f"\n{'='*60}")
            print(f"Task {i+1}/{len(tasks)}: {task['query'][:60]}...")
            print(f"{'='*60}")

        result = EvaluationResult(
            task_id=task["id"],
            query=task["query"],
            domain=task["domain"],
            difficulty=task["difficulty"],
            expected_topics=task["expected_topics"],
        )

        # --- Run Baseline ---
        if verbose:
            print("  Running baseline (single prompt)...")
        try:
            start = time.time()
            result.baseline_response = baseline_eval.evaluate(task["query"])
            result.baseline_time_seconds = time.time() - start
            result.baseline_success = len(result.baseline_response) > 100

            # Score baseline
            baseline_scores = judge.score_response(
                task["query"], result.baseline_response, task["expected_topics"]
            )
            result.baseline_quality_score = baseline_scores.get("overall", 0)
            result.baseline_topic_coverage = judge.compute_topic_coverage(
                result.baseline_response, task["expected_topics"]
            )
            result.baseline_source_count = result.baseline_response.lower().count("http")

            if verbose:
                print(f"  Baseline: quality={result.baseline_quality_score:.1f}, "
                      f"coverage={result.baseline_topic_coverage:.1%}, "
                      f"time={result.baseline_time_seconds:.1f}s")
        except Exception as e:
            if verbose:
                print(f"  Baseline error: {e}")

        # --- Run Agent ---
        if verbose:
            print("  Running agent (multi-step ReAct)...")
        try:
            start = time.time()
            result.agent_response = agent_eval.evaluate(task["query"], task["id"])
            result.agent_time_seconds = time.time() - start
            result.agent_success = len(result.agent_response) > 200

            # Score agent
            agent_scores = judge.score_response(
                task["query"], result.agent_response, task["expected_topics"]
            )
            result.agent_quality_score = agent_scores.get("overall", 0)
            result.agent_topic_coverage = judge.compute_topic_coverage(
                result.agent_response, task["expected_topics"]
            )
            result.agent_source_count = result.agent_response.lower().count("http")

            if verbose:
                print(f"  Agent:    quality={result.agent_quality_score:.1f}, "
                      f"coverage={result.agent_topic_coverage:.1%}, "
                      f"time={result.agent_time_seconds:.1f}s")
        except Exception as e:
            if verbose:
                print(f"  Agent error: {e}")

        # Compute improvements
        if result.baseline_quality_score > 0:
            result.quality_improvement = (
                (result.agent_quality_score - result.baseline_quality_score)
                / result.baseline_quality_score * 100
            )
        if result.baseline_topic_coverage > 0:
            result.topic_coverage_improvement = (
                (result.agent_topic_coverage - result.baseline_topic_coverage)
                / result.baseline_topic_coverage * 100
            )

        results.append(result)

    # --- Aggregate Results ---
    summary = BenchmarkSummary(
        total_tasks=len(results),
        agent_avg_topic_coverage=_safe_avg([r.agent_topic_coverage for r in results]),
        baseline_avg_topic_coverage=_safe_avg([r.baseline_topic_coverage for r in results]),
        agent_avg_quality=_safe_avg([r.agent_quality_score for r in results]),
        baseline_avg_quality=_safe_avg([r.baseline_quality_score for r in results]),
        agent_success_rate=_safe_avg([float(r.agent_success) for r in results]),
        baseline_success_rate=_safe_avg([float(r.baseline_success) for r in results]),
        agent_avg_sources=_safe_avg([float(r.agent_source_count) for r in results]),
        baseline_avg_sources=_safe_avg([float(r.baseline_source_count) for r in results]),
        results=[asdict(r) for r in results],
    )

    # Overall improvement (factual completeness + task success weighted)
    if summary.baseline_avg_quality > 0:
        summary.overall_improvement = (
            (summary.agent_avg_quality - summary.baseline_avg_quality)
            / summary.baseline_avg_quality * 100
        )

    return summary


def _safe_avg(values: list[float]) -> float:
    """Compute average, returning 0 for empty lists."""
    return sum(values) / len(values) if values else 0.0
