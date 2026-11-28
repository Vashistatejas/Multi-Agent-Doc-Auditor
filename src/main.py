"""Main entry point for the Conflict and Duplication Detection Agent."""

import asyncio
import logging
import json
import os
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from dotenv import load_dotenv

from .agents.conflict_detector_agent import ConflictDetectorAgent

load_dotenv()
logging.basicConfig(level=logging.WARNING)

app = typer.Typer(
    name="conflict-detector",
    help="Detect conflicts, duplications, and inconsistencies in documents.",
)
console = Console()
# Spinners go to stderr so `--json` output on stdout stays machine-readable.
progress_console = Console(stderr=True)


def get_agent(
    persist_dir: Optional[str] = None,
    collection: str = "knowledge_base",
) -> ConflictDetectorAgent:
    """Create and return the agent instance."""
    return ConflictDetectorAgent(
        persist_directory=persist_dir,
        collection_name=collection,
        similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.85")),
        conflict_confidence_threshold=float(
            os.getenv("CONFLICT_CONFIDENCE_THRESHOLD", "0.7")
        ),
    )


@app.command()
def analyse(
    file_path: str = typer.Argument(..., help="Path to the document to analyse"),
    persist_dir: Optional[str] = typer.Option(
        None, "--persist-dir", "-d", help="Local Qdrant path (ignored when QDRANT_URL is set)"
    ),
    collection: str = typer.Option(
        "knowledge_base", "--collection", "-c", help="Qdrant collection name"
    ),
    output_json: bool = typer.Option(
        False, "--json", "-j", help="Output results as JSON"
    ),
):
    """Analyse a document for conflicts, duplications, and inconsistencies."""
    path = Path(file_path)
    if not path.exists():
        console.print(f"[red]Error: File not found: {file_path}[/red]")
        raise typer.Exit(1)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=progress_console,
    ) as progress:
        progress.add_task("Analyzing document...", total=None)

        try:
            agent = get_agent(persist_dir, collection)
            result = agent.analyse_document_sync(str(path))
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)

    if output_json:
        print(json.dumps(result.to_dict(), indent=2))
        return

    console.print()
    console.print(Panel(f"[bold]Analysis Results for {path.name}[/bold]"))

    summary_table = Table(title="Summary")
    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Value", style="green")

    summary_table.add_row("Total Chunks", str(result.summary["total_chunks"]))
    summary_table.add_row(
        "Chunks Added to Knowledge Base",
        str(result.summary["chunks_added_to_knowledge"]),
    )
    summary_table.add_row("Duplications Found", str(len(result.duplications)))
    summary_table.add_row("Conflicts Found", str(len(result.conflicts)))
    summary_table.add_row("Inconsistencies Found", str(len(result.inconsistencies)))

    console.print(summary_table)

    # Display agent contribution with metrics
    if result.agents_used:
        console.print()
        console.print(Panel("[bold]Agent Contributions[/bold]", border_style="blue"))
        
        # Create a table for agent metrics
        agent_table = Table(show_header=True, header_style="bold magenta", box=None)
        agent_table.add_column("Agent", style="cyan", width=20)
        agent_table.add_column("Summary", style="white", width=50)
        agent_table.add_column("Network", style="yellow", justify="right", width=12)
        agent_table.add_column("Calc", style="green", justify="right", width=12)
        agent_table.add_column("Tokens", style="blue", justify="right", width=10)
        
        for agent in result.agents_used:
            icon = {
                "Orchestrator": "🎯",
                "DuplicationAgent": "🔍",
                "ConflictAgent": "⚠️",
                "InconsistencyAgent": "📋",
            }.get(agent.agent_name, "•")
            
            # Format metrics
            network_ms = f"{agent.metrics.network_time_ms:.0f}ms" if agent.metrics.network_time_ms > 0 else "-"
            calc_ms = f"{agent.metrics.calculation_time_ms:.0f}ms"
            tokens = str(agent.metrics.token_usage.total_tokens) if agent.metrics.token_usage.total_tokens > 0 else "-"
            
            agent_table.add_row(
                f"{icon} {agent.agent_name}",
                agent.one_liner[:50] + "..." if len(agent.one_liner) > 50 else agent.one_liner,
                network_ms,
                calc_ms,
                tokens,
            )
        
        console.print(agent_table)
        
        # Print totals
        total_network = sum(a.metrics.network_time_ms for a in result.agents_used)
        total_calc = sum(a.metrics.calculation_time_ms for a in result.agents_used)
        total_tokens = sum(a.metrics.token_usage.total_tokens for a in result.agents_used)
        
        console.print()
        console.print(f"  [dim]Totals: Network {total_network:.0f}ms | Calculation {total_calc:.0f}ms | Tokens {total_tokens}[/dim]")

    if result.duplications:
        console.print()
        dup_table = Table(title="[yellow]Duplications[/yellow]")
        dup_table.add_column("Type", style="yellow")
        dup_table.add_column("Similarity", style="green")
        dup_table.add_column("Source", style="cyan")
        dup_table.add_column("Similar To", style="cyan")

        for dup in result.duplications[:10]:
            dup_table.add_row(
                dup.duplication_type,
                f"{dup.similarity_score:.1%}",
                Path(dup.source_chunk.source_file).name,
                Path(dup.similar_chunk.source_file).name,
            )

        console.print(dup_table)

    if result.conflicts:
        console.print()
        conflict_table = Table(title="[red]Conflicts[/red]")
        conflict_table.add_column("Severity", style="red")
        conflict_table.add_column("Type", style="yellow")
        conflict_table.add_column("Description", style="white")
        conflict_table.add_column("Confidence", style="green")

        for conflict in result.conflicts[:10]:
            conflict_table.add_row(
                conflict.severity.value.upper(),
                conflict.conflict_type,
                conflict.description,
                f"{conflict.confidence:.0%}",
            )

        console.print(conflict_table)

    if result.inconsistencies:
        console.print()
        inc_table = Table(title="[magenta]Inconsistencies[/magenta]")
        inc_table.add_column("Type", style="magenta")
        inc_table.add_column("Description", style="white")
        inc_table.add_column("Confidence", style="green")

        for inc in result.inconsistencies[:10]:
            inc_table.add_row(
                inc.inconsistency_type.value,
                inc.description,
                f"{inc.confidence:.0%}",
            )

        console.print(inc_table)


@app.command()
def add(
    path: str = typer.Argument(..., help="Path to file or directory to add"),
    persist_dir: Optional[str] = typer.Option(
        None, "--persist-dir", "-d", help="Local Qdrant path (ignored when QDRANT_URL is set)"
    ),
    collection: str = typer.Option(
        "knowledge_base", "--collection", "-c", help="Qdrant collection name"
    ),
):
    """Add documents to the knowledge base."""
    target = Path(path)
    if not target.exists():
        console.print(f"[red]Error: Path not found: {path}[/red]")
        raise typer.Exit(1)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=progress_console,
    ) as progress:
        progress.add_task("Adding to knowledge base...", total=None)

        agent = get_agent(persist_dir, collection)

        if target.is_dir():
            result = agent.add_knowledge_directory(str(target))
            console.print(
                f"[green]Added {result['chunks_added']} chunks from {result['directory']}[/green]"
            )
        else:
            from .knowledge.document_loader import DocumentLoader

            loader = DocumentLoader()
            chunks = loader.load_document(target)
            added = agent.vector_store.add_chunks(chunks)
            console.print(f"[green]Added {added} chunks from {target.name}[/green]")

    console.print(f"Total chunks in knowledge base: {agent.knowledge_base_count}")


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    n_results: int = typer.Option(5, "--results", "-n", help="Number of results"),
    persist_dir: Optional[str] = typer.Option(
        None, "--persist-dir", "-d", help="Local Qdrant path (ignored when QDRANT_URL is set)"
    ),
    collection: str = typer.Option(
        "knowledge_base", "--collection", "-c", help="Qdrant collection name"
    ),
):
    """Search the knowledge base."""
    agent = get_agent(persist_dir, collection)
    results = agent.vector_store.search(query, n_results=n_results)

    if not results:
        console.print("[yellow]No results found.[/yellow]")
        return

    table = Table(title=f"Search Results for: {query}")
    table.add_column("Score", style="green")
    table.add_column("Source", style="cyan")
    table.add_column("Section", style="yellow")
    table.add_column("Content", style="white")

    for result in results:
        content = result.content[:100] + "..." if len(result.content) > 100 else result.content
        table.add_row(
            f"{result.similarity_score:.2%}",
            Path(result.source_file).name,
            result.section_title or "N/A",
            content,
        )

    console.print(table)


@app.command()
def duplications(
    persist_dir: Optional[str] = typer.Option(
        None, "--persist-dir", "-d", help="Local Qdrant path (ignored when QDRANT_URL is set)"
    ),
    collection: str = typer.Option(
        "knowledge_base", "--collection", "-c", help="Qdrant collection name"
    ),
    within_document: bool = typer.Option(
        False, "--within", "-w", help="Check duplications within same document"
    ),
    output_json: bool = typer.Option(
        False, "--json", "-j", help="Output results as JSON"
    ),
):
    """Find duplications across the knowledge base."""
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=progress_console,
    ) as progress:
        progress.add_task("Finding duplications...", total=None)

        agent = get_agent(persist_dir, collection)
        dups = agent.duplication_detector.find_all_duplications(
            check_within_document=within_document
        )
        summary = agent.duplication_detector.get_duplication_summary(dups)

    if output_json:
        print(json.dumps({
            "summary": summary,
            "duplications": [d.to_dict() for d in dups],
        }, indent=2))
        return

    console.print(Panel(f"[bold]Found {len(dups)} duplications[/bold]"))

    if dups:
        table = Table(title="Duplications")
        table.add_column("Type", style="yellow")
        table.add_column("Similarity", style="green")
        table.add_column("File A", style="cyan")
        table.add_column("File B", style="cyan")

        for dup in dups[:20]:
            table.add_row(
                dup.duplication_type,
                f"{dup.similarity_score:.1%}",
                Path(dup.source_chunk.source_file).name,
                Path(dup.similar_chunk.source_file).name,
            )

        console.print(table)


@app.command()
def conflicts(
    topic: str = typer.Argument(..., help="Topic to check for conflicts"),
    persist_dir: Optional[str] = typer.Option(
        None, "--persist-dir", "-d", help="Local Qdrant path (ignored when QDRANT_URL is set)"
    ),
    collection: str = typer.Option(
        "knowledge_base", "--collection", "-c", help="Qdrant collection name"
    ),
    output_json: bool = typer.Option(
        False, "--json", "-j", help="Output results as JSON"
    ),
):
    """Check for conflicts on a specific topic."""
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=progress_console,
    ) as progress:
        progress.add_task("Checking for conflicts...", total=None)

        agent = get_agent(persist_dir, collection)

        results = agent.vector_store.search(topic, n_results=10)
        if len(results) < 2:
            console.print("[yellow]Not enough related content found.[/yellow]")
            return

        from .knowledge.document_loader import DocumentChunk

        chunks = [
            DocumentChunk(
                content=r.content,
                document_id=r.document_id,
                chunk_id=r.chunk_id,
                source_file=r.source_file,
                page_number=r.page_number,
                section_title=r.section_title,
            )
            for r in results
        ]

        conflicts_found = agent.conflict_detector.detect_conflicts(chunks)
        summary = agent.conflict_detector.get_conflict_summary(conflicts_found)

    if output_json:
        print(json.dumps({
            "topic": topic,
            "summary": summary,
            "conflicts": [c.to_dict() for c in conflicts_found],
        }, indent=2))
        return

    console.print(Panel(f"[bold]Conflicts for topic: {topic}[/bold]"))
    console.print(f"Found {len(conflicts_found)} conflicts")

    if conflicts_found:
        table = Table(title="Conflicts")
        table.add_column("Severity", style="red")
        table.add_column("Type", style="yellow")
        table.add_column("Description", style="white")
        table.add_column("Confidence", style="green")

        for conflict in conflicts_found:
            table.add_row(
                conflict.severity.value.upper(),
                conflict.conflict_type,
                conflict.description,
                f"{conflict.confidence:.0%}",
            )

        console.print(table)


@app.command()
def clear(
    persist_dir: Optional[str] = typer.Option(
        None, "--persist-dir", "-d", help="Local Qdrant path (ignored when QDRANT_URL is set)"
    ),
    collection: str = typer.Option(
        "knowledge_base", "--collection", "-c", help="Qdrant collection name"
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Skip confirmation"
    ),
):
    """Clear the knowledge base."""
    if not force:
        confirm = typer.confirm("Are you sure you want to clear the knowledge base?")
        if not confirm:
            raise typer.Abort()

    agent = get_agent(persist_dir, collection)
    agent.clear_knowledge_base()
    console.print("[green]Knowledge base cleared.[/green]")


def _format_chat_response(response: str) -> None:
    """Format and display chat response with proper structure."""
    # Clean up escape characters
    cleaned = response.replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")
    
    # Try to parse as JSON for structured output
    try:
        data = json.loads(cleaned)
        _display_structured_response(data)
        return
    except json.JSONDecodeError:
        pass
    
    # Check if response contains embedded JSON (common pattern)
    import re
    json_match = re.search(r'```json\s*(.*?)\s*```', cleaned, re.DOTALL)
    if json_match:
        try:
            # Display text before JSON
            before_json = cleaned[:json_match.start()].strip()
            if before_json:
                console.print(Panel(before_json, title="[bold green]Agent Response[/bold green]", border_style="green"))
            
            data = json.loads(json_match.group(1))
            _display_structured_response(data)
            
            # Display text after JSON
            after_json = cleaned[json_match.end():].strip()
            if after_json:
                console.print()
                console.print(after_json)
            return
        except json.JSONDecodeError:
            pass
    
    # Plain text response - just clean and display
    console.print(Panel(cleaned, title="[bold green]Agent Response[/bold green]", border_style="green"))


def _display_structured_response(data: dict | list) -> None:
    """Display structured JSON data in a formatted way."""
    if isinstance(data, list):
        # List of search results or chunks
        _display_chunks_table(data)
        return
    
    if not isinstance(data, dict):
        console.print(str(data))
        return
    
    # Handle different response structures
    if "error" in data:
        console.print(f"[red]Error: {data['error']}[/red]")
        return
    
    # Display summary if present
    if "summary" in data:
        summary = data["summary"]
        if isinstance(summary, dict):
            summary_table = Table(title="Summary", show_header=False)
            summary_table.add_column("Property", style="cyan")
            summary_table.add_column("Value", style="green")
            for key, value in summary.items():
                summary_table.add_row(str(key).replace("_", " ").title(), str(value))
            console.print(summary_table)
        else:
            console.print(Panel(str(summary), title="Summary"))
    
    # Display topic if present
    if "topic" in data:
        console.print(f"\n[bold]Topic:[/bold] {data['topic']}")
    
    # Display search results / chunks
    for key in ["results", "chunks", "duplications", "conflicts", "inconsistencies"]:
        if key in data and data[key]:
            console.print()
            _display_chunks_table(data[key], title=key.title())


def _display_chunks_table(items: list, title: str = "Results") -> None:
    """Display a list of chunks/results in a formatted table."""
    if not items:
        console.print(f"[yellow]No {title.lower()} found.[/yellow]")
        return
    
    # Detect the structure of items
    sample = items[0] if items else {}
    
    if "chunk_id" in sample or "source_file" in sample or "content" in sample:
        # Search results / chunks - display each as a styled card
        console.print(f"\n[bold magenta]━━━ {title} ━━━[/bold magenta]")
        
        for i, item in enumerate(items[:15], 1):  # Limit to 15 items
            chunk_id = item.get("chunk_id", "N/A")
            # Truncate chunk_id for display
            if len(chunk_id) > 25:
                chunk_id = chunk_id[:22] + "..."
            
            content = item.get("content", "")
            # Clean content - preserve some structure
            content = content.replace("\n", " ").strip()
            # Allow longer content for readability
            if len(content) > 150:
                content = content[:147] + "..."
            
            source = item.get("source_file", "")
            if source:
                source = Path(source).name
            
            section = item.get("section_title", "")
            similarity = item.get("similarity_score")
            
            # Build header line
            header_parts = [f"[dim]#{i}[/dim]", f"[cyan]{chunk_id}[/cyan]"]
            if similarity is not None:
                header_parts.append(f"[green]({similarity:.0%} match)[/green]")
            header = "  ".join(header_parts)
            
            # Source line
            source_line = f"[blue]📄 {source}[/blue]"
            if section:
                source_line += f"  [dim]→ {section}[/dim]"
            
            console.print()
            console.print(header)
            console.print(source_line)
            console.print(f"[bold white]{content}[/bold white]")
            console.print("[dim]─" * 60 + "[/dim]")
        
        if len(items) > 15:
            console.print(f"\n[dim]... and {len(items) - 15} more results[/dim]")
        return
    
    # For other types, use table format
    table = Table(title=title)
    
    if "description" in sample:
        # Conflicts or inconsistencies - make these stand out too
        console.print(f"\n[bold red]━━━ {title} ━━━[/bold red]")
        
        for i, item in enumerate(items[:15], 1):
            conflict_type = item.get("conflict_type", item.get("inconsistency_type", item.get("type", "N/A")))
            description = item.get("description", "")
            confidence = item.get("confidence", 0)
            severity = item.get("severity", "")
            
            # Header with severity indicator
            severity_color = {"high": "red", "medium": "yellow", "low": "green"}.get(str(severity).lower(), "white")
            header = f"[dim]#{i}[/dim]  [yellow]{conflict_type}[/yellow]"
            if severity:
                header += f"  [{severity_color}]■ {str(severity).upper()}[/{severity_color}]"
            if isinstance(confidence, (int, float)):
                header += f"  [green]({confidence:.0%} confidence)[/green]"
            
            console.print()
            console.print(header)
            console.print(f"[bold white]{description}[/bold white]")
            console.print("[dim]─" * 60 + "[/dim]")
        
        if len(items) > 15:
            console.print(f"\n[dim]... and {len(items) - 15} more items[/dim]")
        return
    
    if "similarity_score" in sample and "source_chunk" in sample:
        # Duplications
        console.print(f"\n[bold yellow]━━━ {title} ━━━[/bold yellow]")
        
        for i, item in enumerate(items[:15], 1):
            dup_type = item.get("duplication_type", "N/A")
            similarity = item.get("similarity_score", 0)
            source = item.get("source_chunk", {}).get("source_file", "")
            similar = item.get("similar_chunk", {}).get("source_file", "")
            
            header = f"[dim]#{i}[/dim]  [yellow]{dup_type}[/yellow]  [green]({similarity:.1%} similar)[/green]"
            
            console.print()
            console.print(header)
            console.print(f"[blue]📄 {Path(source).name if source else 'N/A'}[/blue]  ↔  [blue]📄 {Path(similar).name if similar else 'N/A'}[/blue]")
            console.print("[dim]─" * 60 + "[/dim]")
        
        if len(items) > 15:
            console.print(f"\n[dim]... and {len(items) - 15} more items[/dim]")
        return
    
    # Generic fallback display
    table.add_column("Key", style="cyan")
    table.add_column("Value", style="white")
    for item in items[:15]:
        if isinstance(item, dict):
            for k, v in item.items():
                val_str = str(v)
                if len(val_str) > 80:
                    val_str = val_str[:77] + "..."
                table.add_row(str(k), val_str)
            table.add_row("---", "---")
        else:
            table.add_row("-", str(item)[:80])
    
    console.print(table)
    
    if len(items) > 15:
        console.print(f"[dim]... and {len(items) - 15} more items[/dim]")


@app.command()
def chat(
    persist_dir: Optional[str] = typer.Option(
        None, "--persist-dir", "-d", help="Local Qdrant path (ignored when QDRANT_URL is set)"
    ),
    collection: str = typer.Option(
        "knowledge_base", "--collection", "-c", help="Qdrant collection name"
    ),
):
    """Start an interactive chat session with the agent."""
    agent = get_agent(persist_dir, collection)

    console.print(Panel(
        "[bold]Conflict Detection Agent[/bold]\n\n"
        "Commands:\n"
        "  /analyse <file>  - Analyse a document\n"
        "  /add <path>      - Add to knowledge base\n"
        "  /search <query>  - Search knowledge base\n"
        "  /quit            - Exit chat\n\n"
        "Or just ask questions about conflicts and duplications.",
        title="Interactive Mode"
    ))

    while True:
        try:
            user_input = console.input("[bold cyan]You:[/bold cyan] ")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Goodbye![/yellow]")
            break

        if not user_input.strip():
            continue

        if user_input.strip().lower() in ["/quit", "/exit", "quit", "exit"]:
            console.print("[yellow]Goodbye![/yellow]")
            break

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task("Thinking...", total=None)
            response = asyncio.run(agent.chat(user_input))

        console.print()
        _format_chat_response(response)
        console.print()


@app.command()
def info(
    persist_dir: Optional[str] = typer.Option(
        None, "--persist-dir", "-d", help="Local Qdrant path (ignored when QDRANT_URL is set)"
    ),
    collection: str = typer.Option(
        "knowledge_base", "--collection", "-c", help="Qdrant collection name"
    ),
):
    """Show information about the knowledge base."""
    agent = get_agent(persist_dir, collection)

    table = Table(title="Knowledge Base Info")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Vector Store", agent.vector_store.location)
    table.add_row("Collection Name", collection)
    table.add_row("Total Chunks", str(agent.knowledge_base_count))

    console.print(table)

    # Show source files
    source_files = agent.vector_store.get_source_files()
    if source_files:
        console.print()
        files_table = Table(title="Source Files")
        files_table.add_column("#", style="dim")
        files_table.add_column("File", style="cyan")

        for i, source_file in enumerate(source_files, 1):
            files_table.add_row(str(i), Path(source_file).name)

        console.print(files_table)

    # Show topics (section titles) that can be used with conflicts/inconsistencies commands
    topics = agent.vector_store.get_topics()
    if topics:
        console.print()
        topics_table = Table(title="Topics (use with 'conflicts' or 'inconsistencies' commands)")
        topics_table.add_column("#", style="dim")
        topics_table.add_column("Topic", style="yellow")

        for i, topic in enumerate(topics, 1):
            topics_table.add_row(str(i), topic)

        console.print(topics_table)
        
        console.print()
        console.print("[dim]Example: conflict-detector conflicts \"topic name\"[/dim]")
    elif agent.knowledge_base_count > 0:
        # No section titles found, but there is content - show sample snippets
        console.print()
        console.print("[yellow]No section titles found in documents.[/yellow]")
        console.print("[dim]You can query any topic based on document content.[/dim]")
        
        samples = agent.vector_store.get_sample_content(max_samples=5, max_length=80)
        if samples:
            console.print()
            samples_table = Table(title="Sample Content (for topic ideas)")
            samples_table.add_column("#", style="dim")
            samples_table.add_column("Content Preview", style="white")

            for i, sample in enumerate(samples, 1):
                samples_table.add_row(str(i), sample)

            console.print(samples_table)
        
        console.print()
        console.print("[dim]Example: conflict-detector conflicts \"your topic here\"[/dim]")
    else:
        console.print()
        console.print("[yellow]Knowledge base is empty. Add documents first.[/yellow]")


def main():
    """Main entry point."""
    app()


if __name__ == "__main__":
    main()
