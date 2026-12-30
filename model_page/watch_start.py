"""Starts watch.py on Hugging Face (about 50 min, $5)."""
from pathlib import Path

from huggingface_hub import HfApi, Volume

B, BUILD, api = "zbibaka/yaqin-runs", Path(__file__).parents[1], HfApi()
api.batch_bucket_files(B, add=[(str(BUILD / f), f"code-watch/{f}") for f in ("yaqin_train.py", "yaqin_model.py", "darija_numbers.py", "number_fixer.py")]
                       + [(str(BUILD / f"out/yaqin/{t}.jsonl"), f"code-watch/{t}.jsonl") for t in ("dev", "hand", "hand2", "hand3")]
                       + [(str(Path(__file__).with_name("watch.py")), "code-watch/watch.py")])
run = ("uv pip install --system -q modal torch transformers==5.27.1 trl==1.20.0 peft==0.22.0 accelerate datasets flash-linear-attention && cp -r /code /tmp/code && cd /tmp/code"
       " && python -c 'import torch; assert torch.cuda.is_available()' && YAQIN_ROOT=/tmp/yaqin python -X utf8 watch.py")
job = api.run_job(image="ghcr.io/astral-sh/uv:python3.12-bookworm", command=["bash", "-lc", run], flavor="h200", timeout="80m", name="yaqin-watch", volumes=[
    Volume(type="bucket", source=B, mount_path="/outputs"), Volume(type="bucket", source=B, mount_path="/code", path="code-watch", read_only=True)])
print(job.id, job.url)
