"""Detached experiment driver: run a list of `python run.py ...` commands one at a time (never two timed runs at
once), skipping run ids whose results json already exists. Usage: python scripts/run_plan.py outputs/plan.json"""

import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> None:
    plan = json.loads(pathlib.Path(sys.argv[1]).read_text())
    log = ROOT / "outputs" / "plan.log"
    with log.open("a") as fh:
        fh.write(f"=== start {time.strftime('%H:%M:%S')} ({len(plan)} runs)\n")
        for cmd in plan:
            rid = cmd[cmd.index("--run-id") + 1]
            if (ROOT / "outputs" / "results" / f"{rid}.json").exists():
                fh.write(f"{rid} | skipped (exists)\n")
                fh.flush()
                continue
            r = subprocess.run([sys.executable, "run.py", *cmd], cwd=ROOT, capture_output=True, text=True)
            line = (r.stdout.strip().splitlines() or [""])[-1]
            if r.returncode:
                line = f"{rid} | FAILED: " + " / ".join(r.stderr.strip().splitlines()[-3:])
            fh.write(line + "\n")
            fh.flush()
        fh.write(f"=== done {time.strftime('%H:%M:%S')}\n")


if __name__ == "__main__":
    main()
