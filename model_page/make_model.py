"""Starts the job that builds and uploads Yaqin's model (job.py). The Hugging Face key goes only to Hugging Face's own job.

    python -X utf8 model_page/make_model.py
"""
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

api, bucket = HfApi(), "zbibaka/yaqin-runs"
assert api.model_info("zbibaka/yaqin").private or input("The model is public: replace it? (yes) ") == "yes"
api.batch_bucket_files(bucket, add=[(Path(__file__).with_name("job.py"), "code-publish/job.py")])
job = api.run_job(image="ghcr.io/astral-sh/uv:python3.12-bookworm", flavor="l4x1", timeout="60m", name="yaqin-publish", secrets={"HF_TOKEN": get_token()},
                  command=["bash", "-lc", "uv pip install --system -q torch transformers==5.27.1 peft==0.22.0 accelerate modal numpy huggingface_hub && python -X utf8 /b/code-publish/job.py"],
                  volumes=[Volume(type="bucket", source=bucket, mount_path="/b", read_only=True)])
print(job.id, job.url)
