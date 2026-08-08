"""prism-ingest — download, normalize, and load catalogs.

    prism-ingest list
    prism-ingest download  --dataset abo
    prism-ingest normalize --dataset abo [--limit 5000]
    prism-ingest load      --dataset abo
    prism-ingest run       --dataset abo      # all three
    prism-ingest images    --dataset abo      # 3.25GB, only needed for Phase 2
"""

from __future__ import annotations

import sys

import typer
from rich.console import Console
from rich.table import Table

from prism_ingest.config import SOLR_CORE, SOLR_URL, Paths
from prism_ingest.pipelines.load_solr import clear_core, load_to_solr
from prism_ingest.pipelines.normalize import read_catalog, write_catalog
from prism_ingest.registry import available, load_dataset

app = typer.Typer(add_completion=False, help="Prism ingest pipelines")
console = Console()

DATASET = typer.Option(..., "--dataset", "-d", help="Dataset name (see `prism-ingest list`)")


@app.command("list")
def list_datasets() -> None:
    """Show registered datasets."""
    paths = Paths.default()
    table = Table(title="Registered datasets")
    table.add_column("name", style="cyan")
    table.add_column("kind")
    table.add_column("adapter")
    for name, kind, type_ in available(paths):
        table.add_row(name, kind, type_)
    console.print(table)
    console.print(f"[dim]configs: {paths.datasets}[/dim]")


@app.command()
def download(dataset: str = DATASET) -> None:
    """Fetch raw files. Idempotent — existing files are skipped."""
    load_dataset(dataset, Paths.default()).download()


@app.command()
def images(dataset: str = DATASET) -> None:
    """Fetch and extract the image archive (Phase 2; not needed for lexical search)."""
    adapter = load_dataset(dataset, Paths.default())
    if not hasattr(adapter, "download_images"):
        console.print(f"[yellow]{dataset} has no image archive step[/yellow]")
        raise typer.Exit(1)
    adapter.download_images()


@app.command()
def normalize(
    dataset: str = DATASET,
    limit: int | None = typer.Option(None, "--limit", help="Stop after N docs (smoke tests)"),
) -> None:
    """Adapter -> CatalogDoc -> parquet."""
    paths = Paths.default()
    adapter = load_dataset(dataset, paths)
    if not hasattr(adapter, "iter_docs"):
        console.print(f"[red]{dataset} is not a catalog adapter[/red]")
        raise typer.Exit(1)
    console.print(f"[bold]Normalizing {dataset}[/bold]")
    write_catalog(adapter.iter_docs(), paths.catalog(adapter.name), limit=limit)


@app.command()
def load(
    dataset: str = DATASET,
    solr_url: str = typer.Option(SOLR_URL, "--solr-url"),
    core: str = typer.Option(SOLR_CORE, "--core"),
    replace: bool = typer.Option(
        False, "--replace", help="Delete this source's existing docs first"
    ),
) -> None:
    """Parquet -> Solr."""
    paths = Paths.default()
    adapter = load_dataset(dataset, paths)
    if replace:
        clear_core(solr_url, core, source=adapter.name)
    console.print(f"[bold]Loading {dataset} into {core}[/bold]")
    load_to_solr(read_catalog(paths.catalog(adapter.name)), solr_url, core)


@app.command()
def run(
    dataset: str = DATASET,
    limit: int | None = typer.Option(None, "--limit"),
    solr_url: str = typer.Option(SOLR_URL, "--solr-url"),
    core: str = typer.Option(SOLR_CORE, "--core"),
) -> None:
    """download -> normalize -> load."""
    paths = Paths.default()
    adapter = load_dataset(dataset, paths)
    adapter.download()
    write_catalog(adapter.iter_docs(), paths.catalog(adapter.name), limit=limit)
    load_to_solr(read_catalog(paths.catalog(adapter.name)), solr_url, core)


@app.command()
def clear(
    core: str = typer.Option(SOLR_CORE, "--core"),
    solr_url: str = typer.Option(SOLR_URL, "--solr-url"),
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Only this source"),
) -> None:
    """Delete documents from Solr."""
    source = load_dataset(dataset, Paths.default()).name if dataset else None
    clear_core(solr_url, core, source=source)


def main() -> None:
    try:
        app()
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as e:
        console.print(f"[red]error:[/red] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
