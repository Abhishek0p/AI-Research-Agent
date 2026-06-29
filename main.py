"""
CLI entry point for the AI Research Agent.

Run research queries from the command line without the Streamlit UI.
Usage: python main.py --query "Your research question here"
"""

import argparse
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from src.config import Config
from src.agent.graph import stream_research_agent
from src.memory.memory_manager import MemoryManager
from src.models.report_generator import save_report

console = Console()


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="🔬 AI Research Agent - Autonomous multi-step research",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --query "What are the latest advances in quantum computing?"
  python main.py --query "Compare Python vs Rust for systems programming" --max-iter 3
  python main.py --query "Impact of AI on healthcare" --save
        """,
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        required=True,
        help="The research question to investigate",
    )
    parser.add_argument(
        "--max-iter", "-m",
        type=int,
        default=None,
        help=f"Maximum research iterations (default: {Config.MAX_ITERATIONS})",
    )
    parser.add_argument(
        "--save", "-s",
        action="store_true",
        help="Save the report to a file",
    )
    parser.add_argument(
        "--thread-id", "-t",
        type=str,
        default="cli-default",
        help="Thread ID for memory persistence",
    )

    args = parser.parse_args()

    # Validate configuration
    errors = Config.validate()
    if errors:
        console.print("\n[bold red]! Configuration Error[/bold red]")
        for err in errors:
            console.print(f"  [red]• {err}[/red]")
        console.print("\n[dim]Create a .env file from .env.example and add your API keys.[/dim]")
        sys.exit(1)

    # Display header
    console.print()
    console.print(Panel.fit(
        f"[bold]AI Research Agent[/bold]\n\n"
        f"[dim]Query:[/dim] {args.query}\n"
        f"[dim]Max Iterations:[/dim] {args.max_iter or Config.MAX_ITERATIONS}\n"
        f"[dim]Model:[/dim] {Config.GEMINI_MODEL}",
        border_style="bright_blue",
    ))
    console.print()

    # Run the agent
    memory_manager = MemoryManager()
    final_report = None
    step_count = 0

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Starting research...", total=None)

        try:
            for node_name, state_update in stream_research_agent(
                query=args.query,
                thread_id=args.thread_id,
                memory_manager=memory_manager,
                max_iterations=args.max_iter,
            ):
                step_count += 1
                messages = state_update.get("messages", [])

                if messages:
                    last_msg = messages[-1]
                    content = (
                        last_msg.content
                        if hasattr(last_msg, "content")
                        else str(last_msg)
                    )

                    # Update progress
                    node_labels = {
                        "planner": "Planning research...",
                        "researcher": "Researching...",
                        "reflector": "Evaluating findings...",
                        "synthesizer": "Writing report...",
                    }
                    progress.update(
                        task,
                        description=node_labels.get(node_name, f"Running {node_name}..."),
                    )

                    # Print step output
                    console.print(f"\n[bold cyan]Step {step_count} — {node_name.title()}[/bold cyan]")
                    console.print(Markdown(content[:1500]))

                if state_update.get("report_generated"):
                    final_report = state_update.get("report", "")

        except KeyboardInterrupt:
            console.print("\n[yellow]Research interrupted by user.[/yellow]")
            sys.exit(0)
        except Exception as e:
            console.print(f"\n[bold red]Error:[/bold red] {str(e)}")
            sys.exit(1)

    # Display final report
    if final_report:
        console.print("\n")
        console.print(Panel(
            Markdown(final_report),
            title="[bold]Research Report[/bold]",
            border_style="bright_magenta",
            padding=(1, 2),
        ))

        # Save if requested
        if args.save:
            filepath = save_report(final_report, args.query)
            console.print(f"\n[green]Report saved to:[/green] {filepath}")

        # Save to long-term memory
        memory_manager.add_conversation_summary(args.query, final_report[:200])

        console.print(f"\n[dim]Research completed in {step_count} steps.[/dim]\n")
    else:
        console.print("\n[yellow]No report was generated. Try adjusting your query.[/yellow]")


if __name__ == "__main__":
    main()
