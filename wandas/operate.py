"""
operate.py — bulk write operations on W&B runs.

All functions accept a RunsDF or list[RunDF].
Destructive operations default to dry_run=True.
"""

from __future__ import annotations

from .runs import RunDF, RunsDF


def _iter(runs) -> list[RunDF]:
    if isinstance(runs, RunsDF):
        return runs.runs
    return list(runs)


def tag(runs, label: str, dry_run: bool = False) -> None:
    """Add a tag to all runs that don't already have it."""
    for r in _iter(runs):
        if label not in r._run.tags:
            if dry_run:
                print(f"[dry_run] would tag {r.meta['name']!r} <- {label!r}")
            else:
                r._run.tags.append(label)
                r._run.update()
                print(f"Tagged {r.meta['name']!r} <- {label!r}")


def untag(runs, label: str, dry_run: bool = False) -> None:
    """Remove a tag from all runs that have it."""
    for r in _iter(runs):
        if label in r._run.tags:
            if dry_run:
                print(f"[dry_run] would untag {r.meta['name']!r} <- {label!r}")
            else:
                r._run.tags.remove(label)
                r._run.update()
                print(f"Untagged {r.meta['name']!r} <- {label!r}")


def update_config(
    runs,
    key: str,
    value,
    overwrite: bool = False,
    dry_run: bool = False,
) -> None:
    """
    Backfill a config key across runs.

    overwrite=False (default): only set if the key is missing.
    overwrite=True: always set.
    """
    for r in _iter(runs):
        if not overwrite and key in r._run.config:
            continue
        if dry_run:
            print(f"[dry_run] would set {r.meta['name']!r} config[{key!r}] = {value!r}")
        else:
            r._run.config[key] = value
            r._run.update()
            print(f"Updated {r.meta['name']!r} config[{key!r}] = {value!r}")


def delete(runs, dry_run: bool = True) -> None:
    """
    Delete runs. Defaults to dry_run=True — pass dry_run=False to actually delete.

    WARNING: irreversible.
    """
    items = _iter(runs)
    if dry_run:
        print(f"[dry_run] would delete {len(items)} run(s):")
        for r in items:
            print(f"  {r.meta['name']!r} ({r.meta['id']})")
    else:
        for r in items:
            print(f"Deleting {r.meta['name']!r} ({r.meta['id']})...")
            r._run.delete()
