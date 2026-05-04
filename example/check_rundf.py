import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from wandas import WandbProject

project = WandbProject("saibo-geng", "zip2zip")
print(project)

print("\n=== project.runs() ===")
rdf = project.runs(filters={"state": "finished"})
print(rdf)

print("\n=== rdf.df['meta'].head() ===")
print(rdf.df["meta"].head())

print("\n=== rdf.df['summary'].head() ===")
print(rdf.df["summary"].head())

print("\n=== rdf.best('val_CLM_loss', n=3) ===")
print(rdf.best("val_CLM_loss", n=3)[["meta", "summary"]])

print("\n=== project.run(single id) ===")
first_id = rdf.df["meta", "id"].iloc[0]
r = project.run(first_id)
print(r)
print("  config:\n", r.config)
print("  summary:\n", r.summary)

print("\n=== project.runs_by_ids() ===")
two_ids = rdf.df["meta", "id"].iloc[:2].tolist()
rdf2 = project.runs_by_ids(two_ids)
print(rdf2)
print(rdf2.df["meta"])

print("\n=== rdf.runs[0].history (lazy) ===")
print(rdf.runs[0].history.head())
