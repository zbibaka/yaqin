"""Runs in a Hugging Face job: the training of v3a once more, tested 13 times on the way. For the overfitting graph only, its weights aren't kept."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/code")
import trl
import yaqin_train as y
from transformers import TrainerCallback

STOPS = {0, 50, 100, 200, 400, 700, 1000, 1400, 1960, 2400, 2900, 3400, 3920}
OUT = Path("/outputs/watch")
rows, rng = y.read("/outputs/v3a/rows.jsonl"), random.Random(y.SEED)


def some(xs):
    return [x for kind, n in (("call", 300), ("number", 100)) for x in rng.sample([x for x in xs if x["kind"] == kind], n)]


SETS = {"seen": some(rows), "same writer": some(y.read("dev.jsonl")), **{t: y.read(f"{t}.jsonl") for t in ("hand", "hand2", "hand3")}}
every = [(s, r) for s, xs in SETS.items() for r in xs]


class Watch(TrainerCallback):
    def test(self, step, model, tok):
        side, cache, tok.padding_side = tok.padding_side, model.config.use_cache, "left"
        model.config.use_cache = True
        got = y.answer(model, tok, [r for _, r in every])
        model.config.use_cache, tok.padding_side = cache, side
        model.train()
        keep = [{"set": s, "kind": r["kind"], "at": r.get("at"), "act": r["act"], "said": r["messages"][1]["content"], "truth": r["messages"][2]["content"], **a} for (s, r), a in zip(every, got, strict=True)]
        OUT.mkdir(exist_ok=True)
        (OUT / f"{step:04}.json").write_text(json.dumps(keep, ensure_ascii=False), encoding="utf-8")
        print("WATCH", step, {s: f"{sum(y.right(k) for k in keep if k['set'] == s)}/{len(xs)}" for s, xs in SETS.items()}, flush=True)

    def on_train_begin(self, args, state, control, model=None, processing_class=None, **_):
        self.test(0, model, processing_class)

    def on_step_end(self, args, state, control, model=None, processing_class=None, **_):
        if state.global_step in STOPS or state.global_step == state.max_steps:
            self.test(state.global_step, model, processing_class)


class Trainer(trl.SFTTrainer):
    def __init__(self, *a, callbacks=(), **k):
        super().__init__(*a, callbacks=[*callbacks, Watch()], **k)


trl.SFTTrainer = Trainer  # learn() is used as it is, so the training is the same
r = y.learn.local("watch", rows, [])
(OUT / "loss.json").write_text(json.dumps(r["loss"]))
