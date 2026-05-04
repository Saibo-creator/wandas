"""
runs.py — W&B run data as structured pandas objects.

    WandbProject  entry point: .runs()  .run()  .runs_by_ids()

    RunDF   single run:  .meta  .config  .summary  .history  .system
    RunsDF  many runs:   .df (MultiIndex)  .runs (list[RunDF])
                         .best()  .filter()  .histories()
                         .plot_line()  .plot_summary()  .plot_config_vs_metric()  .plot_correlation()
"""

from __future__ import annotations

import pandas as pd
import wandb


class WandbProject:
    """
    Entry point for a W&B project.

    Examples
    --------
    project = WandbProject("saibo-geng", "zip2zip")

    rdf = project.runs(filters={"state": "finished"})
    rdf = project.runs_by_ids(["c8eee6c0", "e3518f87"])
    r   = project.run("c8eee6c0")
    """

    def __init__(self, entity: str, project: str) -> None:
        self.entity = entity
        self.project = project
        self._api = wandb.Api()

    @property
    def _path(self) -> str:
        return f"{self.entity}/{self.project}"

    def runs(
        self,
        filters: dict | None = None,
        order: str = "-created_at",
    ) -> RunsDF:
        """Fetch runs matching filters. Returns a RunsDF."""
        raw = list(self._api.runs(self._path, filters=filters or {}, order=order))
        return RunsDF(raw)

    def run(self, run_id: str) -> RunDF:
        """Fetch a single run by id."""
        return RunDF(self._api.run(f"{self._path}/{run_id}"))

    def runs_by_ids(self, ids: list[str]) -> RunsDF:
        """Fetch specific runs by id. Preserves the order of ids."""
        raw = [self._api.run(f"{self._path}/{rid}") for rid in ids]
        return RunsDF(raw)

    def __repr__(self) -> str:
        return f"WandbProject({self.entity!r}/{self.project!r})"


class RunDF:
    """
    Wraps a single W&B run.

    Eager:  .meta  .config  .summary  (cheap, always loaded)
    Lazy:   .history  .system         (API calls, loaded on first access)
    """

    def __init__(self, run) -> None:
        self._run = run
        self.meta = pd.Series({
            "id": run.id,
            "name": run.name,
            "state": run.state,
            "tags": run.tags,
            "created_at": run.created_at,
            "url": run.url,
        })
        self.config = pd.Series({
            k: v for k, v in run.config.items() if not k.startswith("_")
        })
        self.summary = pd.Series({
            k: v for k, v in run.summary.items()
            if not k.startswith("_") and isinstance(v, (int, float, str, bool))
        })
        self._history: pd.DataFrame | None = None
        self._system: pd.DataFrame | None = None

    @property
    def history(self) -> pd.DataFrame:
        """Per-step metrics logged via run.log(). Fetched on first access."""
        if self._history is None:
            self._history = pd.DataFrame(self._run.scan_history())
        return self._history

    @property
    def system(self) -> pd.DataFrame:
        """System metrics (GPU, CPU, RAM). Fetched on first access."""
        if self._system is None:
            self._system = pd.DataFrame(self._run.scan_history(stream="events"))
        return self._system

    def __repr__(self) -> str:
        return f"RunDF(name={self.meta['name']!r}, state={self.meta['state']!r})"


class RunsDF:
    """
    Collection of runs.

    .df    — MultiIndex DataFrame (meta + config + summary), eager
    .runs  — list[RunDF], for per-run history/system access

    Examples
    --------
    project = WandbProject("saibo-geng", "zip2zip")
    rdf = project.runs(filters={"state": "finished"})

    rdf.df["summary"]
    rdf.best("val_CLM_loss", n=3)
    rdf.filter(state="finished")
    rdf.histories(keys=["lr", "_step"])
    rdf.runs[0].history
    rdf.plot_line("train_CLM_loss")
    """

    def __init__(self, runs) -> None:
        self.runs: list[RunDF] = [
            r if isinstance(r, RunDF) else RunDF(r) for r in runs
        ]
        self.df: pd.DataFrame = self._build_df()

    def _build_df(self) -> pd.DataFrame:
        rows = []
        for r in self.runs:
            row: dict[tuple, object] = {}
            for k, v in r.meta.items():
                row[("meta", k)] = v
            for k, v in r.config.items():
                row[("config", k)] = v
            for k, v in r.summary.items():
                row[("summary", k)] = v
            rows.append(row)
        df = pd.DataFrame(rows)
        df.columns = pd.MultiIndex.from_tuples(df.columns)
        return df

    def best(self, metric: str, n: int = 5, ascending: bool = True) -> pd.DataFrame:
        """Top-n rows from .df sorted by a summary metric."""
        return (
            self.df
            .sort_values(("summary", metric), ascending=ascending)
            .head(n)
            .reset_index(drop=True)
        )

    def filter(self, **conditions) -> RunsDF:
        """
        Filter by exact match on meta or config columns. Returns a new RunsDF.

        filter(state="finished")
        filter(state="finished", random_init=True)
        """
        mask = pd.Series(True, index=self.df.index)
        for key, value in conditions.items():
            if ("meta", key) in self.df.columns:
                mask &= self.df["meta", key] == value
            elif ("config", key) in self.df.columns:
                mask &= self.df["config", key] == value
            else:
                raise KeyError(f"'{key}' not found in meta or config.")
        kept = self.df[mask].index.tolist()
        return RunsDF([self.runs[i] for i in kept])

    def histories(self, keys: list[str] | None = None) -> pd.DataFrame:
        """
        Fetch and concatenate per-step histories for all runs.
        Returns a long-format DataFrame with a leading 'run_name' column.
        keys= filters server-side (pass None for all columns).
        """
        frames = []
        for r in self.runs:
            hist = pd.DataFrame(r._run.scan_history(keys=keys))
            hist.insert(0, "run_name", r.meta["name"])
            frames.append(hist)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def plot_line(self, metric: str, **kwargs) -> tuple:
        """Line plot of a metric over steps for all runs."""
        from .viz import plot_line
        hist = self.histories(keys=[metric, "_step"])
        return plot_line(hist, metric, **kwargs)

    def plot_summary(self, metric: str, **kwargs) -> tuple:
        """Horizontal bar chart comparing a final metric across runs."""
        from .viz import plot_summary
        return plot_summary(self.df, metric, **kwargs)

    def plot_config_vs_metric(self, config_key: str, metric: str, **kwargs) -> tuple:
        """Scatter plot of a config hyperparameter vs a summary metric."""
        from .viz import plot_config_vs_metric
        return plot_config_vs_metric(self.df, config_key, metric, **kwargs)

    def plot_correlation(self, **kwargs) -> tuple:
        """Heatmap of correlations among summary metrics."""
        from .viz import plot_correlation
        return plot_correlation(self.df, **kwargs)

    # --- write operations ---

    def tag(self, label: str, dry_run: bool = False) -> None:
        """Add a tag to all runs that don't already have it."""
        from .operate import tag
        tag(self, label, dry_run=dry_run)

    def untag(self, label: str, dry_run: bool = False) -> None:
        """Remove a tag from all runs that have it."""
        from .operate import untag
        untag(self, label, dry_run=dry_run)

    def update_config(self, key: str, value, overwrite: bool = False, dry_run: bool = False) -> None:
        """Backfill a config key. overwrite=False only sets missing keys."""
        from .operate import update_config
        update_config(self, key, value, overwrite=overwrite, dry_run=dry_run)

    def delete(self, dry_run: bool = True) -> None:
        """Delete all runs. Defaults to dry_run=True — pass dry_run=False to actually delete."""
        from .operate import delete
        delete(self, dry_run=dry_run)

    def __len__(self) -> int:
        return len(self.runs)

    def __repr__(self) -> str:
        return f"RunsDF({len(self.runs)} runs)"
