"""Download helpers.

Every download is idempotent and resumable-by-skip: partial files are written to `.partial`
and only renamed on success, so an interrupted run never leaves a truncated file that a
later run mistakes for complete.
"""

from __future__ import annotations

import sys
from pathlib import Path

import httpx


def download_file(url: str, dest: Path, *, force: bool = False, timeout: float = 60.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"  skip (exists)  {dest.name}")
        return dest

    partial = dest.with_suffix(dest.suffix + ".partial")
    with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with partial.open("wb") as fh:
            for chunk in r.iter_bytes(chunk_size=1 << 20):
                fh.write(chunk)
                done += len(chunk)
                if total and sys.stderr.isatty():
                    pct = 100 * done / total
                    print(
                        f"\r  {dest.name}  {pct:5.1f}%  ({done/1e6:.0f}/{total/1e6:.0f} MB)",
                        end="",
                        file=sys.stderr,
                    )
    if total and sys.stderr.isatty():
        print(file=sys.stderr)
    partial.rename(dest)
    print(f"  done           {dest.name}")
    return dest
