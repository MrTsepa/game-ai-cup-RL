"""Modal cloud training launcher.

Usage:
    uv run modal run scripts/modal_train.py --config configs/exp24_vs_s3.yaml
    uv run modal run scripts/modal_train.py --config configs/exp24_vs_s3.yaml --gpu a10g

    # Download results after training
    uv run modal volume ls gaic-rl-runs
    uv run modal volume get gaic-rl-runs exp24_vs_s3 -o runs/exp24_vs_s3/
"""

import modal
from pathlib import Path

app = modal.App("gaic-rl")

vol = modal.Volume.from_name("gaic-rl-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("g++", "make", "swig")
    .pip_install("uv")
    .add_local_dir(".", remote_path="/root/project", copy=True,
                   ignore=lambda p: any(x in str(p) for x in [
                       ".venv/", "runs/", "__pycache__/", ".git/",
                       "wandb/", ".dylib", ".so",
                   ]))
    .run_commands(
        "cd /root/project && uv sync --quiet",
        "cd /root/project/gaic_rl/opponents && make",
    )
)


@app.function(
    image=image,
    cpu=16,
    memory=32768,
    timeout=8 * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("wandb-secret")],
)
def train(config_path: str, resume_from: str = ""):
    import subprocess, shutil, os

    work = Path("/root/work")
    shutil.copytree("/root/project", str(work))

    # Parse run name
    import re
    with open(work / config_path) as f:
        match = re.search(r'^run:\s*(\S+)', f.read(), re.MULTILINE)
    run_name = match.group(1) if match else "unknown"

    # Point runs dir to volume so checkpoints persist in real-time
    vol_run_dir = Path("/vol") / run_name
    vol_run_dir.mkdir(parents=True, exist_ok=True)
    local_runs = work / "runs"
    local_runs.mkdir(exist_ok=True)
    (local_runs / run_name).symlink_to(vol_run_dir)

    # Restore checkpoint from volume if needed
    if resume_from:
        for suffix in ["", ".zip"]:
            for prefix in ["", "runs/"]:
                vol_path = Path("/vol") / (prefix + resume_from + suffix)
                if vol_path.exists():
                    local_path = work / (resume_from + suffix)
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(vol_path), str(local_path))
                    print(f"Restored: {vol_path} -> {local_path}")
                    break

    print(f"=== Training: {config_path} ===")
    env = os.environ.copy()
    env["WANDB_PROJECT"] = "gaic-rl"

    result = subprocess.run(
        ["uv", "run", "python", "-m", "gaic_rl.training.runner", config_path],
        cwd=str(work), env=env,
    )

    vol.commit()
    print(f"Saved {run_name} to volume")
    return result.returncode


@app.local_entrypoint()
def main(config: str, gpu: str = "T4"):
    import yaml

    if not Path(config).exists():
        print(f"Error: {config} not found")
        return

    with open(config) as f:
        cfg = yaml.safe_load(f)

    run_name = cfg.get("run", "unknown")
    resume_from = cfg.get("resume_from", "")

    # Auto-upload resume checkpoint if it exists locally
    if resume_from:
        import subprocess
        for suffix in [".zip", ""]:
            local_ckpt = Path(resume_from + suffix)
            if local_ckpt.exists():
                print(f"Uploading checkpoint: {local_ckpt}")
                subprocess.run([
                    "uv", "run", "modal", "volume", "put", "gaic-rl-runs",
                    str(local_ckpt), str(local_ckpt),
                    "--force",
                ])
                break

    print(f"Launching on Modal:")
    print(f"  Config: {config}")
    print(f"  Run:    {run_name}")
    print(f"  GPU:    {gpu}")
    print(f"  Resume: {resume_from or 'fresh'}")
    print()

    returncode = train.remote(config, resume_from)

    if returncode == 0:
        print(f"\nDone! Download results:")
        print(f"  uv run modal volume get gaic-rl-runs {run_name} -o runs/{run_name}/")
    else:
        print(f"\nFailed with code {returncode}")
