"""Launch the RoboTwin stable_2.0 evaluator and summarize this run only."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
from statistics import mean
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="A task name such as adjust_bottle, or all")
    parser.add_argument("setting", choices=("demo_clean", "demo_randomized", "both"))
    args = parser.parse_args()
    root = Path(os.environ["ROBOTWIN"]).resolve()
    dry = os.getenv("DRY_RUN") == "1"
    settings = ["demo_clean", "demo_randomized"] if args.setting == "both" else [args.setting]
    if args.task == "all":
        tasks = sorted(p.stem for p in (root / "envs").glob("[a-z]*.py"))
        if len(tasks) != 50:
            parser.error(f"Expected 50 task files under {root / 'envs'}, found {len(tasks)}. Use stable_2.0.")
    else:
        tasks = [args.task]
    if any(not re.fullmatch(r"[a-z][a-z0-9_]*", task) for task in tasks):
        parser.error("Invalid RoboTwin task name")
    seed = int(os.getenv("SEED", "42"))
    tag = "krug_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = Path(os.getenv("LOG_DIR", str(Path(os.environ["RUN_ROOT"]) / "eval"))) / tag
    if not dry:
        required = [root / "script/eval_policy.py", root / "policy/KRUG/deploy_policy.py"]
        required += [root / "task_config" / f"{s}.yml" for s in settings]
        required += [root / "envs" / f"{t}.py" for t in tasks]
        required += [Path(os.environ[k]) for k in ("VAE", "T5", "KRUG_POLICY", "TOKENIZER")]
        if os.getenv("MODEL_CONFIG"):
            required.append(Path(os.environ["MODEL_CONFIG"]))
        for path in required:
            if not path.exists():
                parser.error(f"Missing {path}. See docs/environment.md.")
        output.mkdir(parents=True, exist_ok=False)
        print(f"Writing results to {output}", flush=True)
        table = output / "tasks.csv"
        table.write_text("setting,task,seed,success_rate_pct\n")
    scores = {}
    for setting in settings:
        rates = []
        for task in tasks:
            cmd = [sys.executable, "script/eval_policy.py", "--config", "policy/KRUG/deploy_policy.yml",
                   "--overrides", "--task_name", task, "--task_config", setting,
                   "--ckpt_setting", tag, "--seed", str(seed), "--policy_name", "KRUG"]
            print(shlex.join(cmd), flush=True)
            if dry:
                continue
            subprocess.run(cmd, cwd=root, check=True)
            folder = root / "eval_result" / task / "KRUG" / setting / tag
            files = list(folder.glob("*/_result.txt"))
            if len(files) != 1:
                raise RuntimeError(f"Expected one result in {folder}, found {len(files)}")
            rate = float(files[0].read_text().strip().splitlines()[-1])
            if not 0 <= rate <= 1:
                raise ValueError(f"Invalid success rate in {files[0]}")
            rates.append(rate * 100)
            with table.open("a", newline="") as handle:
                csv.writer(handle).writerow([setting, task, seed, f"{rate * 100:.4f}"])
        if rates:
            scores[setting] = {"tasks": len(rates), "mean_success_rate_pct": round(mean(rates), 4)}
            (output / "summary.json").write_text(json.dumps(scores, indent=2) + "\n")
            print(setting, scores[setting], flush=True)


if __name__ == "__main__":
    main()
