"""
ScholarPipe CLI

Command-line interface for running the pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="scholarpipe",
        description="ScholarPipe - PDF to Knowledge Base Pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ── ingest ─────────────────────────────────────────────────────
    ingest_parser = subparsers.add_parser("ingest", help="Ingest PDF files")
    ingest_parser.add_argument("path", help="PDF file or directory path")
    ingest_parser.add_argument(
        "--no-entities", action="store_true",
        help="Skip entity extraction (faster, no LLM needed)",
    )

    # ── ask ────────────────────────────────────────────────────────
    ask_parser = subparsers.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("question", help="Your question")
    ask_parser.add_argument("--papers", nargs="*", help="Filter by paper IDs")

    # ── export-kg ──────────────────────────────────────────────────
    export_parser = subparsers.add_parser("export-kg", help="Export knowledge graph")
    export_parser.add_argument(
        "--format", choices=["json", "html", "gexf"], default="json",
        help="Export format",
    )
    export_parser.add_argument("--output", "-o", help="Output file path")

    # ── serve ──────────────────────────────────────────────────────
    serve_parser = subparsers.add_parser("serve", help="Start API server")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)

    # ── ui ─────────────────────────────────────────────────────────
    ui_parser = subparsers.add_parser("ui", help="Start Streamlit UI")
    ui_parser.add_argument("--port", type=int, default=8501)

    # ── stats ──────────────────────────────────────────────────────
    subparsers.add_parser("stats", help="Show pipeline statistics")

    # ── Parse args ─────────────────────────────────────────────────
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    # Late import to avoid slow startup
    from rich.console import Console
    from rich.table import Table
    console = Console()

    if args.command == "ingest":
        from src.pipeline import ScholarPipeline
        pipeline = ScholarPipeline()
        path = Path(args.path)

        if path.is_file():
            console.print(f"[bold blue]Ingesting:[/] {path.name}")
            result = pipeline.ingest(path, extract_entities=not args.no_entities)
            console.print(f"[bold green]Done![/]")
            table = Table(title="Ingestion Result")
            table.add_column("Field", style="cyan")
            table.add_column("Value", style="white")
            for k, v in result.items():
                table.add_row(str(k), str(v))
            console.print(table)
        elif path.is_dir():
            console.print(f"[bold blue]Ingesting directory:[/] {path}")
            results = pipeline.ingest_directory(path, extract_entities=not args.no_entities)
            console.print(f"[bold green]Processed {len(results)} files[/]")
            for r in results:
                if "error" in r:
                    console.print(f"  [red]✗[/] {r.get('file', '?')}: {r['error']}")
                else:
                    console.print(f"  [green]✓[/] {r.get('title', '?')} ({r.get('chunks', 0)} chunks)")
        else:
            console.print(f"[red]Path not found:[/] {path}")
            sys.exit(1)

    elif args.command == "ask":
        from src.pipeline import ScholarPipeline
        pipeline = ScholarPipeline()
        console.print(f"\n[bold blue]Question:[/] {args.question}\n")
        result = pipeline.ask(args.question, paper_ids=args.papers)
        console.print(f"[bold green]Answer:[/]\n{result['answer']}\n")
        if result.get("citations"):
            console.print(f"\n[bold cyan]Sources ({len(result['citations'])}):[/]")
            for c in result["citations"]:
                console.print(
                    f"  📄 {c.get('paper_title', 'Unknown')} "
                    f"(Page {c.get('page_numbers', [])})"
                )

    elif args.command == "export-kg":
        from src.pipeline import ScholarPipeline
        pipeline = ScholarPipeline()
        fmt = args.format
        output = args.output

        if fmt == "json":
            data = pipeline.export_kg_json(output)
            if not output:
                console.print_json(json.dumps(data, indent=2, default=str))
            else:
                console.print(f"[green]Exported to {output}[/]")
        elif fmt == "html":
            path = pipeline.export_kg_html(output or "knowledge_graph.html")
            console.print(f"[green]Exported to {path}[/]")
        elif fmt == "gexf":
            path = pipeline.kg.export_gexf(output or "knowledge_graph.gexf")
            console.print(f"[green]Exported to {path}[/]")

    elif args.command == "serve":
        import uvicorn
        console.print(f"[bold blue]Starting API server on {args.host}:{args.port}[/]")
        uvicorn.run(
            "src.api.server:app",
            host=args.host,
            port=args.port,
            reload=False,
        )

    elif args.command == "ui":
        import subprocess
        console.print(f"[bold blue]Starting Streamlit UI on port {args.port}[/]")
        subprocess.run([
            "streamlit", "run", "src/ui/streamlit_app.py",
            "--server.port", str(args.port),
            "--server.address", "0.0.0.0",
        ])

    elif args.command == "stats":
        from src.pipeline import ScholarPipeline
        pipeline = ScholarPipeline()
        stats = pipeline.get_stats()
        console.print_json(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
