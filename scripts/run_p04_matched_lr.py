#!/usr/bin/env python3
"""Eight-job matched-LR completion queue with minimum-loss checkpoint selection.

The journal suite covers all seeds. This subset is for replaying the last
eight jobs separately. Set GPUS to override the original two-worker allocation.
"""
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from checkpoint_selection import completed_run

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
MAIN = str(ROOT / "src" / "main.py")
BASE = Path(os.environ.get("SECPFL_EXP_ROOT", ROOT / "experiments")) / "batch1_aligned"

JOBS = [
    ("llama3b_centralized_s43", ["--method", "centralized", "--model", "llama3b", "--seed", "43", "--rounds", "3", "--lr", "5e-5", "--dirichlet_alpha", "0.5", "--no_client_eval"]),
    ("llama3b_ffa_lora_s41",    ["--method", "ffa_lora",    "--model", "llama3b", "--seed", "41", "--rounds", "15", "--lr", "5e-5", "--dirichlet_alpha", "0.5"]),
    ("llama3b_flora_r32_s41",   ["--method", "flora",       "--model", "llama3b", "--seed", "41", "--rounds", "15", "--lr", "5e-5", "--dirichlet_alpha", "0.5", "--r_max_tiers", "32"]),
    ("llama3b_flora_r32_s43",   ["--method", "flora",       "--model", "llama3b", "--seed", "43", "--rounds", "15", "--lr", "5e-5", "--dirichlet_alpha", "0.5", "--r_max_tiers", "32"]),
    ("llama3b_fedex_lora_s41",  ["--method", "fedex_lora",  "--model", "llama3b", "--seed", "41", "--rounds", "15", "--lr", "5e-5", "--dirichlet_alpha", "0.5"]),
    ("llama3b_fedex_lora_s43",  ["--method", "fedex_lora",  "--model", "llama3b", "--seed", "43", "--rounds", "15", "--lr", "5e-5", "--dirichlet_alpha", "0.5"]),
    ("llama3b_lora_fair_s41",   ["--method", "lora_fair",   "--model", "llama3b", "--seed", "41", "--rounds", "15", "--lr", "5e-5", "--dirichlet_alpha", "0.5"]),
    ("llama3b_lora_fair_s43",   ["--method", "lora_fair",   "--model", "llama3b", "--seed", "43", "--rounds", "15", "--lr", "5e-5", "--dirichlet_alpha", "0.5"]),
]

GPUS = [g.strip() for g in os.environ.get("GPUS", "0,1").split(",") if g.strip()]


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main() -> None:
    pending = []
    skipped = []
    jobs = {name: args + ["--select_by", "val_loss", "--patience", "10"] for name, args in JOBS}
    for name, extra in jobs.items():
        if completed_run(BASE / name, extra):
            skipped.append(name)
        else:
            pending.append((name, extra))

    print(f"[{ts()}] P0-4 Runner started (PID={os.getpid()}) | Already Done={len(skipped)} | Pending={len(pending)} | GPUs={GPUS}", flush=True)
    if skipped:
        print(f"[{ts()}] Skipped: {', '.join(skipped)}", flush=True)

    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
    })

    running = {}  # gpu -> (name, proc, log_f, t0)
    done = list(skipped)
    failed = []

    def launch(g: str) -> bool:
        while pending:
            name, extra = pending.pop(0)
            out_dir = BASE / name
            if completed_run(out_dir, extra):
                done.append(name)
                print(f"[{ts()}] [SKIP  GPU {g}] {name} (results.json already exists)", flush=True)
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            lf = open(out_dir / "train.log", "w", encoding="utf-8")
            cmd = [PY, "-u", MAIN, "--gpu", g, "--save_dir", str(out_dir), "--quiet"] + extra
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            running[g] = (name, proc, lf, time.time())
            print(f"[{ts()}] [START GPU {g}] {name} (PID={proc.pid})", flush=True)
            return True
        return False

    for g in GPUS:
        if launch(g):
            time.sleep(6)

    while running:
        time.sleep(10)
        for g in list(running.keys()):
            name, proc, lf, t0 = running[g]
            rc = proc.poll()
            if rc is not None:
                lf.close()
                del running[g]
                dt = (time.time() - t0) / 60.0
                if rc == 0 and completed_run(BASE / name, jobs[name]):
                    done.append(name)
                    print(f"[{ts()}] [DONE  GPU {g}] {name} ({dt:.1f} min) [{len(done)}/{len(JOBS)}]", flush=True)
                else:
                    failed.append((name, rc))
                    print(f"[{ts()}] [FAIL  GPU {g}] {name} rc={rc} ({dt:.1f} min)", flush=True)
                launch(g)

    print(f"[{ts()}] P0-4 ALL FINISHED: done={len(done)}/{len(JOBS)}, failed={len(failed)}", flush=True)
    if failed:
        print(f"[{ts()}] FAILED JOBS: {failed}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
