"""
Benchmark runner — executes the full evaluation suite and generates
comparison charts and a results summary.

Usage:
  python evaluation/run_benchmark.py                    # Run all 50 tasks
  python evaluation/run_benchmark.py --num-tasks 5      # Quick test with 5 tasks
  python evaluation/run_benchmark.py --domain ai_ml     # Filter by domain
"""

import argparse
import json
import os
import sys
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import Config
from evaluation.evaluator import run_evaluation, BenchmarkSummary


def load_tasks(filepath: str = None, domain: str = None, num_tasks: int = None) -> list[dict]:
    """Load benchmark tasks from JSON, optionally filtering by domain."""
    if filepath is None:
        filepath = os.path.join(os.path.dirname(__file__), "benchmark_tasks.json")

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    tasks = data["tasks"]

    if domain:
        tasks = [t for t in tasks if t["domain"] == domain]

    if num_tasks:
        tasks = tasks[:num_tasks]

    return tasks


def generate_charts(summary: BenchmarkSummary, output_dir: str):
    """Generate comparison charts from benchmark results."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  ⚠️  matplotlib not installed. Skipping chart generation.")
        return

    plt.style.use("dark_background")
    fig_dir = output_dir

    # ---- Chart 1: Overall Comparison Bar Chart ----
    fig, ax = plt.subplots(figsize=(10, 6))

    metrics = ["Avg Quality\n(0-10)", "Topic Coverage\n(%)", "Success Rate\n(%)"]
    agent_values = [
        summary.agent_avg_quality,
        summary.agent_avg_topic_coverage * 100,
        summary.agent_success_rate * 100,
    ]
    baseline_values = [
        summary.baseline_avg_quality,
        summary.baseline_avg_topic_coverage * 100,
        summary.baseline_success_rate * 100,
    ]

    x = np.arange(len(metrics))
    width = 0.35

    bars1 = ax.bar(x - width / 2, baseline_values, width, label="Baseline (Single Prompt)",
                   color="#ff6b6b", alpha=0.85, edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + width / 2, agent_values, width, label="ReAct Agent (Ours)",
                   color="#667eea", alpha=0.85, edgecolor="white", linewidth=0.5)

    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title("Agent vs Baseline: Research Quality Comparison",
                 fontsize=14, fontweight="bold", pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(fontsize=11, loc="upper left")
    ax.set_ylim(0, max(max(agent_values), max(baseline_values)) * 1.2)

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f"{height:.1f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f"{height:.1f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "overall_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ---- Chart 2: Per-Task Quality Comparison ----
    if summary.results:
        fig, ax = plt.subplots(figsize=(14, 6))

        task_ids = [r["task_id"] for r in summary.results]
        agent_quality = [r["agent_quality_score"] for r in summary.results]
        baseline_quality = [r["baseline_quality_score"] for r in summary.results]

        ax.plot(range(len(task_ids)), baseline_quality, "o-", color="#ff6b6b",
                label="Baseline", alpha=0.7, markersize=6)
        ax.plot(range(len(task_ids)), agent_quality, "s-", color="#667eea",
                label="ReAct Agent", alpha=0.7, markersize=6)

        ax.fill_between(range(len(task_ids)), baseline_quality, agent_quality,
                        alpha=0.15, color="#667eea")

        ax.set_xlabel("Task ID", fontsize=12, fontweight="bold")
        ax.set_ylabel("Quality Score (0-10)", fontsize=12, fontweight="bold")
        ax.set_title("Per-Task Quality Comparison", fontsize=14, fontweight="bold", pad=20)
        ax.set_xticks(range(len(task_ids)))
        ax.set_xticklabels(task_ids, fontsize=8)
        ax.legend(fontsize=11)
        ax.set_ylim(0, 10.5)
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "per_task_comparison.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # ---- Chart 3: Domain-wise Performance ----
    if summary.results:
        fig, ax = plt.subplots(figsize=(12, 6))

        domains = {}
        for r in summary.results:
            d = r["domain"]
            if d not in domains:
                domains[d] = {"agent": [], "baseline": []}
            domains[d]["agent"].append(r["agent_quality_score"])
            domains[d]["baseline"].append(r["baseline_quality_score"])

        domain_names = list(domains.keys())
        agent_avgs = [sum(domains[d]["agent"]) / len(domains[d]["agent"]) for d in domain_names]
        baseline_avgs = [sum(domains[d]["baseline"]) / len(domains[d]["baseline"]) for d in domain_names]

        x = np.arange(len(domain_names))
        width = 0.35

        ax.bar(x - width / 2, baseline_avgs, width, label="Baseline",
               color="#ff6b6b", alpha=0.85)
        ax.bar(x + width / 2, agent_avgs, width, label="ReAct Agent",
               color="#667eea", alpha=0.85)

        ax.set_ylabel("Avg Quality Score", fontsize=12, fontweight="bold")
        ax.set_title("Performance by Research Domain", fontsize=14, fontweight="bold", pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(domain_names, fontsize=9, rotation=30, ha="right")
        ax.legend(fontsize=11)
        ax.set_ylim(0, 10.5)

        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "domain_comparison.png"), dpi=150, bbox_inches="tight")
        plt.close()

    print(f"  📊 Charts saved to {fig_dir}/")


def print_summary(summary: BenchmarkSummary):
    """Print a formatted summary of benchmark results."""
    print("\n" + "=" * 60)
    print("📊 BENCHMARK RESULTS SUMMARY")
    print("=" * 60)

    print(f"\n  Total Tasks Evaluated: {summary.total_tasks}")
    print(f"\n  {'Metric':<30} {'Baseline':>10} {'Agent':>10} {'Improvement':>12}")
    print(f"  {'-'*62}")

    print(f"  {'Avg Quality Score (0-10)':<30} {summary.baseline_avg_quality:>10.2f} "
          f"{summary.agent_avg_quality:>10.2f} "
          f"{summary.overall_improvement:>+11.1f}%")

    tc_improvement = 0
    if summary.baseline_avg_topic_coverage > 0:
        tc_improvement = (
            (summary.agent_avg_topic_coverage - summary.baseline_avg_topic_coverage)
            / summary.baseline_avg_topic_coverage * 100
        )
    print(f"  {'Avg Topic Coverage':<30} {summary.baseline_avg_topic_coverage:>9.1%} "
          f"{summary.agent_avg_topic_coverage:>9.1%} "
          f"{tc_improvement:>+11.1f}%")

    sr_improvement = 0
    if summary.baseline_success_rate > 0:
        sr_improvement = (
            (summary.agent_success_rate - summary.baseline_success_rate)
            / summary.baseline_success_rate * 100
        )
    print(f"  {'Task Success Rate':<30} {summary.baseline_success_rate:>9.1%} "
          f"{summary.agent_success_rate:>9.1%} "
          f"{sr_improvement:>+11.1f}%")

    print(f"  {'Avg Sources Cited':<30} {summary.baseline_avg_sources:>10.1f} "
          f"{summary.agent_avg_sources:>10.1f}")

    print(f"\n  Overall Quality Improvement: {summary.overall_improvement:+.1f}%")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Run the research agent benchmark suite")
    parser.add_argument("--num-tasks", "-n", type=int, default=None,
                        help="Number of tasks to evaluate (default: all 50)")
    parser.add_argument("--domain", "-d", type=str, default=None,
                        help="Filter tasks by domain (e.g., ai_ml, health)")
    parser.add_argument("--max-iter", type=int, default=3,
                        help="Max agent iterations per task (default: 3)")
    parser.add_argument("--output-dir", "-o", type=str, default="evaluation/results",
                        help="Output directory for results")
    args = parser.parse_args()

    # Validate config
    errors = Config.validate()
    if errors:
        print("⚠️  Configuration Error:")
        for err in errors:
            print(f"  • {err}")
        sys.exit(1)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load tasks
    tasks = load_tasks(domain=args.domain, num_tasks=args.num_tasks)
    print(f"\n🔬 Running benchmark on {len(tasks)} tasks...")
    if args.domain:
        print(f"   Domain filter: {args.domain}")
    print(f"   Max agent iterations: {args.max_iter}")

    # Run evaluation
    summary = run_evaluation(
        tasks=tasks,
        max_agent_iterations=args.max_iter,
        verbose=True,
    )

    # Print results
    print_summary(summary)

    # Save results JSON
    results_file = os.path.join(args.output_dir, "benchmark_results.json")
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "num_tasks": summary.total_tasks,
            "agent_avg_quality": summary.agent_avg_quality,
            "baseline_avg_quality": summary.baseline_avg_quality,
            "overall_improvement": summary.overall_improvement,
            "agent_success_rate": summary.agent_success_rate,
            "baseline_success_rate": summary.baseline_success_rate,
            "results": summary.results,
        }, f, indent=2)
    print(f"\n📁 Results saved to {results_file}")

    # Generate charts
    generate_charts(summary, args.output_dir)


if __name__ == "__main__":
    main()
