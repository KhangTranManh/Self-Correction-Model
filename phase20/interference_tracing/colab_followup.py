"""Run the v1.2 neutral-context check and discovery prefill on Colab."""

import json
import os
from pathlib import Path
import subprocess
import sys


NAME = "phase20-v12-followup"
BASE = Path("/content")


def main():
    bundle = BASE / f"{NAME}.zip"
    root = BASE / NAME
    sys.path.insert(0, str(bundle))
    from phase20.interference_tracing.colab_i1 import run_logged, unpack, utc

    unpack(bundle, root)
    output = root / "out"
    output.mkdir(exist_ok=True)
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    stages = {
        "i1_filler": ["i1_filler", "score", "--manifest", "i1/manifest.json", "--audit", "i1/audit.json", "--output-dir", "out/i1"],
        "i2_discovery": ["i2_prefill", "--manifest", "i2/manifest.json", "--audit", "i2/audit.json",
                         "--output-dir", "out/i2", "--split", "discovery", "--batch-size", "1", "--role-states", "0", "8", "16", "24", "32"],
    }
    attempts = output / "attempts.jsonl"
    complete = {}
    with (output / "run.log").open("a", encoding="utf-8") as log:
        for stage, arguments in stages.items():
            module, *options = arguments
            started = utc()
            log.write(f"\n[{started}] {stage}\n")
            log.flush()
            try:
                run_logged([sys.executable, "-m", f"phase20.interference_tracing.{module}", *options,
                            "--cache-dir", "hf-cache"], root, environment, log)
                complete[stage] = 0
            except subprocess.CalledProcessError as error:
                complete[stage] = error.returncode
            finally:
                with attempts.open("a", encoding="utf-8") as history:
                    history.write(json.dumps({"stage": stage, "started_utc": started, "finished_utc": utc(),
                                              "exit_code": complete.get(stage)}) + "\n")
    target = output / "completion.json"
    pending = target.with_suffix(".pending")
    pending.write_text(json.dumps(complete), encoding="utf-8")
    pending.replace(target)


if __name__ == "__main__":
    main()
