"""Inside one Hugging Face job: Yaqin's final model as one normal model, checked, then uploaded to the private repo zbibaka/yaqin. Started by make_model.py."""
import gzip
import json
import os
import shutil
import sys
from pathlib import Path

B, OUT, REPO = Path("/b"), Path("/tmp/out"), "zbibaka/yaqin"
shutil.copytree(B / "code-small", "/tmp/code")
for f in Path("/tmp/code").glob("*.gz"):
    f.with_suffix("").write_bytes(gzip.decompress(f.read_bytes()))
os.chdir("/tmp/code"), sys.path.insert(0, "/tmp/code")
os.environ["YAQIN_ROOT"] = str(B)

import torch
import yaqin_train as y
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

rows = [r for t in y.TESTS[1:] for r in y.read(f"{t}.jsonl")]


def score(model, tok):
    got = [{**r, **a, "truth": r["messages"][2]["content"], "said": r["messages"][1]["content"]} for r, a in zip(rows, y.answer(model, tok, rows))]
    return sum(map(y.right, got)), got


model, tok = y.load("cal")
model.save_pretrained(OUT), tok.save_pretrained(OUT)
model = AutoModelForCausalLM.from_pretrained(OUT, dtype=torch.bfloat16).to("cuda")  # as a visitor would load it
tok = AutoTokenizer.from_pretrained(OUT, padding_side="left")
n, _ = score(model, tok)
print("RESULT published model:", n, "of", len(rows), flush=True)
assert n >= 254  # 255 when it was measured

(OUT / "questions").mkdir()
shutil.copy(B / "ask/adapter_model.safetensors", OUT / "questions")
cfg = json.loads((B / "ask/adapter_config.json").read_text()) | {"base_model_name_or_path": REPO, "revision": None}
(OUT / "questions/adapter_config.json").write_text(json.dumps(cfg, indent=2))
calls = [r for r in rows if r["kind"] == "call"][:60]
mine = y.answer(PeftModel.from_pretrained(model, OUT / "questions"), tok, calls)
true = y.answer(*y.load("ask"), calls)
print("RESULT questions part: same answer", sum(a["answer"] == b["answer"] for a, b in zip(mine, true)), "of", len(calls), flush=True)
assert all(a["answer"] == b["answer"] for a, b in zip(mine, true))

(OUT / "gguf").mkdir()
for q in ("Q4_K_M", "Q8_0"):
    shutil.copy(B / f"cal_small/{q}.gguf", OUT / f"gguf/yaqin-{q}.gguf")
(OUT / "README.md").unlink(missing_ok=True)
print("RESULT files", [(str(p.relative_to(OUT)), p.stat().st_size) for p in OUT.rglob("*") if p.is_file()], flush=True)
HfApi().upload_folder(repo_id=REPO, folder_path=OUT, commit_message="Yaqin's model: merged, question part, compressed files")
print("RESULT uploaded", flush=True)
