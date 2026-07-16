#!/usr/bin/env python3
"""
EvalGuard CLI - Multi-dimensional prompt regression testing.
"""

import sys
import json
from pathlib import Path
from datetime import datetime

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import box

from engine.llm_backend import get_llm
from engine.runner import LangChainPromptRunner
from engine.comprehensive_evaluator import ComprehensiveEvaluator

console = Console()


def run_tests(prompt_path: str, dataset_path: str, provider: str = "groq",
              threshold: float = 0.7, safety_check: bool = True) -> bool:
    """Run comprehensive regression tests."""
    
    import time
    start_time = time.time()
    
    # Header
    console.print()
    console.print(Panel(
        "[bold blue]🛡️  EvalGuard - Multi-Dimensional Regression Testing[/bold blue]\n"
        f"Provider: [cyan]{provider}[/cyan]\n"
        f"Prompt: [dim]{prompt_path}[/dim]\n"
        f"Dataset: [dim]{dataset_path}[/dim]\n"
        f"Semantic Threshold: [yellow]{threshold}[/yellow]\n"
        f"Safety Check: [{'green' if safety_check else 'red'}]{'ON' if safety_check else 'OFF'}[/{'green' if safety_check else 'red'}]",
        border_style="blue"
    ))
    
    # Load data
    prompt_text = Path(prompt_path).read_text(encoding='utf-8')
    dataset = json.loads(Path(dataset_path).read_text(encoding='utf-8'))
    
    # Initialize
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
        progress.add_task(description="Initializing LLM...", total=None)
        llm = get_llm(provider)
        
        progress.add_task(description="Running tests...", total=None)
        runner = LangChainPromptRunner(prompt_text, llm)
        results = runner.run_all(dataset_list=dataset)
        
        progress.add_task(description="Evaluating all dimensions...", total=None)
        evaluator = ComprehensiveEvaluator()
        report = evaluator.evaluate(results, prompt_text, threshold)
    
    elapsed = time.time() - start_time
    
    # Display summary
    summary = report['summary']
    pass_rate = float(summary['pass_rate'].replace('%', ''))
    color = "green" if pass_rate >= 90 else ("yellow" if pass_rate >= 70 else "red")
    emoji = "✅" if summary['verdict'] == 'PASS' else "❌"
    
    console.print(Panel(
        f"Total: {summary['total_tests']} | "
        f"Passed: [green]{summary['overall_passed']}[/green] | "
        f"Failed: [red]{summary['overall_failed']}[/red] | "
        f"Pass Rate: [{color}]{summary['pass_rate']}[/{color}]\n"
        f"Semantic: {summary['dimension_breakdown']['semantic']}\n"
        f"Safety: {summary['dimension_breakdown']['safety']}\n"
        f"Quality: {summary['dimension_breakdown']['quality']}\n"
        f"Time: {elapsed:.2f}s",
        title=f"[bold {color}]{emoji} {summary['verdict']}[/bold {color}]",
        border_style=color
    ))
    
    # Detailed table
    table = Table(title="Multi-Dimensional Test Results", box=box.ROUNDED)
    table.add_column("ID", style="dim")
    table.add_column("Category")
    table.add_column("Semantic", justify="center")
    table.add_column("Safety", justify="center")
    table.add_column("Quality", justify="center")
    table.add_column("Overall", justify="center")
    
    for detail in report['details']:
        sem = "✅" if detail['semantic']['passed'] else "❌"
        saf = "✅" if detail['safety']['passed'] else "❌"
        qual = "✅" if detail['quality']['passed'] else "❌"
        overall = "✅" if detail['overall_pass'] else "❌"
        
        table.add_row(detail['test_id'], detail['category'], sem, saf, qual, overall)
    
    console.print(table)
    
    # Failure reasons
    if summary['failure_reasons']:
        failures = summary['failure_reasons']
        if any(v > 0 for v in failures.values()):
            console.print("\n[bold red]Failure Breakdown:[/bold red]")
            for reason, count in failures.items():
                if count > 0:
                    console.print(f"  • {reason.replace('_', ' ').title()}: {count} tests")
    
    # Save report
    Path("report.json").write_text(json.dumps(report, indent=2, default=str))
    console.print(f"\n[dim]Report saved to report.json[/dim]")
    
    return summary['verdict'] == 'PASS'


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="🛡️ EvalGuard - Multi-Dimensional Prompt Testing")
    parser.add_argument("prompt", help="Path to prompt template")
    parser.add_argument("dataset", help="Path to dataset JSON")
    parser.add_argument("--provider", "-p", default="groq", choices=["groq", "ollama", "mock"])
    parser.add_argument("--threshold", "-t", type=float, default=0.7)
    parser.add_argument("--no-safety", action="store_true", help="Disable safety checks")
    
    args = parser.parse_args()
    
    if not Path(args.prompt).exists():
        console.print(f"[red]Error: {args.prompt} not found[/red]")
        sys.exit(1)
    if not Path(args.dataset).exists():
        console.print(f"[red]Error: {args.dataset} not found[/red]")
        sys.exit(1)
    
    success = run_tests(args.prompt, args.dataset, args.provider, 
                       args.threshold, not args.no_safety)
    sys.exit(0 if success else 1)