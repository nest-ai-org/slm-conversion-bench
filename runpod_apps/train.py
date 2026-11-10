"""S5 on a RunPod GPU (`bench train --cluster <c> --on runpod`), as modal_apps/train.py:train_adapter runs it on
Modal: bench.train.train_lora, in the training environment (env/train/requirements.lock), on train.gpu, from the
plan decided locally. The dataset is uploaded to the pod and checked against the plan's sha256 there; the
adapter is saved to the volume at /runpod-volume/adapters/<sha256> (where the serving pod loads it from) and
downloaded here, where its sha256 is checked again.

The image: runpod.images.train when set (built from env/runpod/Dockerfile.train, the lock already installed),
otherwise runpod.images.gpu_job with the lock installed onto the volume at the first job (shared with P-4's
reference). The pod terminates itself past train.timeout_s plus an hour (the environment's first build and the
base's load), so runpod.max_pod_hours.job does not cut a long training short.

Unlike Modal's detached run, nothing collects a training whose local process died: the pod trains on until it
ends or reaches its deadline, and its adapter stays on the volume, but the command must be run again."""
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from runpod_apps import pods as rp
from runpod_apps import settings as rs
from runpod_apps.settings import VOLUME, WORK, RunPodError


def train_adapter(config: Dict[str, Any], plan: Dict[str, Any], raw: bytes, destination: Path) -> Dict[str, Any]:
    """Train `plan` on a RunPod GPU pod and download the adapter into `destination` (which must not exist).
    Returns the job's result with the pod's id, its $/h as RunPod billed it, and the pod's seconds, from its
    creation to its termination (what RunPod bills)."""
    provider = rp.make_provider(config)
    settings = provider.settings
    image = settings["images"].get("train") or settings["images"]["gpu_job"]
    timeout = float(config["train"]["timeout_s"])
    gpu = rs.gpu_id(settings, config["train"]["gpu"])
    env = {"HF_TOKEN": rs.secret_ref(settings["secrets"]["hf_token"])} if settings["secrets"].get("hf_token") else {}
    started, created_at = time.monotonic(), datetime.now(timezone.utc).isoformat()
    with provider.job_pod("train", image, gpu=gpu, env=env, hours=timeout / 3600 + 1) as ready:
        remote = ready["remote"]
        provider.clear_stale_train_lock(remote)
        with tempfile.TemporaryDirectory() as work:
            dataset, spec = Path(work) / "dataset.jsonl", Path(work) / "train.json"
            dataset.write_bytes(raw)
            spec.write_text(json.dumps({"plan": plan, "dataset": f"{WORK}/dataset.jsonl"}))
            remote.shell.put(dataset, f"{WORK}/dataset.jsonl")
            remote.shell.put(spec, f"{WORK}/train.json")
        remote.start_job("train", rp.TRAIN_ENV + f'"$PY" -m runpod_apps.job train {WORK}/train.json {WORK}/train.out.json')
        remote.wait_job("train", timeout + 3600, provider.poll_s)  # the first job also builds the environment
        out = remote.read(f"{WORK}/train.out.json")
        if out is None:
            raise RunPodError("the training ended without its output")
        result = json.loads(out)
        remote.shell.get(f"{VOLUME}/adapters/{result['sha256']}", destination)
    return {**result, "pod_id": ready["pod"]["id"], "usd_per_hour": ready["pod"].get("cost"),
            "code_archive_sha256": ready["code_sha256"],
            "pod_seconds": round(time.monotonic() - started, 3), "pod_created_at": created_at}
