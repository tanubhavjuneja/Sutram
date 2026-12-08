"""Compare review queues using exact identifiers and the bundled synthetic answer keys."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aml.loaders import collect_files
from aml.pipeline import Pipeline


def reciprocal_rank(model_scores):
    votes = defaultdict(float)
    for scores in model_scores.values():
        values = pd.Series(scores, dtype=float)
        ranks = values[values.gt(0)].rank(ascending=False, method="average")
        for entity, rank in ranks.items():
            votes[entity] += 1 / (60 + rank)
    return sorted(votes, key=lambda entity: (-votes[entity], entity))


def compare(dataset):
    result = Pipeline(fusion="borda").run(collect_files([str(dataset / "sources")]))
    truth = json.loads((dataset / "answer_key.json").read_text())["entities"]
    owners = defaultdict(set)
    identifiers = result.entity_map.entity_id_by_identifier
    for person, info in truth.items():
        for field in ("account", "phone", "handle"):
            entity = identifiers.get(str(info.get(field, "")))
            if entity is not None:
                owners[entity].add(person)
    anomalies = {person for person, info in truth.items()
                 if info["person_type"] in ("storyline", "surprise")}
    rankings = {"Borda": [r["entity_id"] for r in result.rankings],
                "RRF": reciprocal_rank(result.model_scores)}
    for model, queue in rankings.items():
        hits = {person for entity in queue[:10] if len(owners[entity]) == 1
                for person in owners[entity] if person in anomalies}
        surprises = sum(truth[person]["person_type"] == "surprise" for person in hits)
        print(f"{dataset.parent.name}/{dataset.name}  {model:5s}  {len(hits)}/{len(queue[:10])} reviews  "
              f"{len(hits)}/{len(anomalies)} anomalous people  {surprises} surprise hits")


if __name__ == "__main__":
    for mode in ("full", "none"):
        for dataset in sorted((ROOT / "data/datasets" / mode).glob("set_*")):
            compare(dataset)
