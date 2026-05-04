# wandas

**wandas** = **wandb** + **pandas** + **matplotlib**, working organically together.

Fetch W&B runs as structured pandas DataFrames, analyse them with the full pandas ecosystem, and produce publication-ready figures with matplotlib — all through a single, lightweight interface.

## Install

```bash
pip install -e .
```

## Usage

```python
from wandas import WandbProject, set_style

project = WandbProject("saibo-geng", "zip2zip")

# fetch runs
rdf = project.runs(filters={"state": "finished"})
rdf = project.runs_by_ids(["c8eee6c0", "e3518f87"])
r   = project.run("c8eee6c0")

# analyse
rdf.df["summary"]
rdf.best("val_CLM_loss", n=5)
rdf.filter(state="finished")

# history
hist = rdf.histories(keys=["train_CLM_loss", "_step"])

# plot (returns fig, ax for further customization)
set_style(font_size=11, dpi=300)
fig, ax = rdf.plot_line("train_CLM_loss")
fig, ax = rdf.plot_summary("val_CLM_loss")
fig, ax = rdf.plot_config_vs_metric("learning_rate", "val_CLM_loss")
fig, ax = rdf.plot_correlation()
fig.savefig("out.pdf")

# bulk write ops
rdf.filter(state="crashed").tag("needs-review", dry_run=True)
rdf.filter(state="crashed").tag("needs-review")
rdf.update_config("experiment_group", "v1")
rdf.delete(dry_run=False)  # irreversible
```

## Structure

```
wandas/
├── runs.py      WandbProject · RunDF · RunsDF
├── viz.py       plot_line · plot_summary · plot_config_vs_metric · plot_correlation
├── operate.py   tag · untag · update_config · delete
└── utils.py     smooth
```
