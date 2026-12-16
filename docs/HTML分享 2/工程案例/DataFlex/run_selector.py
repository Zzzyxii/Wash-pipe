import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from accelerate import Accelerator
from dataflex.train.selector.loss_selector import LossSelector
from torch.utils.data import default_collate


class TinyCausalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Embedding(8, 8)
        with torch.no_grad():
            self.logits.weight.zero_()
            self.logits.weight[:, 1] = torch.tensor([5, 3, 1, 0, -2, -4, 0, 0])

    def forward(self, input_ids, labels):
        return SimpleNamespace(logits=self.logits(input_ids))


output = Path(sys.argv[1]).resolve()
output.mkdir(parents=True)
rows = json.loads(Path(__file__).with_name("input.json").read_text(encoding="utf-8"))
dataset = [
    {key: torch.tensor(row[key]) for key in ("input_ids", "labels")}
    for row in rows
]
model = TinyCausalModel()
selector = LossSelector(
    dataset, Accelerator(cpu=True), default_collate, str(output / "cache"),
    focus="high", focus_weight=100.0, score_batch_size=3, score_num_workers=0,
)
all_scores = selector._compute_losses(range(len(dataset)), model, step_id=0)
assert all_scores[:6] == sorted(all_scores[:6])
assert all(math.isnan(score) for score in all_scores[6:])

selector.set_candidate_pool(range(6))
good = selector.select(model, step_id=1, num_samples=2)
assert set(good) == {4, 5}

selector.set_candidate_pool([0, 1])
stale = selector.select(model, step_id=1, num_samples=2)
fresh = selector.select(model, step_id=2, num_samples=2)
assert stale == good and set(fresh) == {0, 1}

selector.set_candidate_pool([6, 7])
unscored = selector.select(model, step_id=3, num_samples=2)
assert set(unscored) == {6, 7}
assert "NaN" in (output / "cache" / "step_3.json").read_text(encoding="utf-8")

summary = {
    "scores": [
        {"index": index, "id": row["id"], "loss": score if math.isfinite(score) else None}
        for index, (row, score) in enumerate(zip(rows, all_scores))
    ],
    "good": {"step": 1, "pool": list(range(6)), "selected": good},
    "stale_pool": {"step": 1, "pool": [0, 1], "selected": stale},
    "fresh_pool_control": {"step": 2, "pool": [0, 1], "selected": fresh},
    "all_unscored": {"step": 3, "pool": [6, 7], "selected": unscored},
}
(output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
