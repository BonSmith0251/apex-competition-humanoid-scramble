"""Launch training without a visible console and keep logs inside the workspace."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "out" / "walking_balance")
    args, extra = parser.parse_known_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.is_relative_to(ROOT / "out"):
        parser.error("Background run directory must be inside this repository's out directory")
    if (run_dir / "status.json").exists() and "--resume" not in extra:
        parser.error("Run already exists; choose a new run directory or explicitly resume")
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-m", "training.train_walk", "--run-dir", str(run_dir), *extra]
    environment = dict(os.environ, PYTHONUNBUFFERED="1", FOR_DISABLE_CONSOLE_CTRL_HANDLER="1")
    flags = 0
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_BREAKAWAY_FROM_JOB
    with (run_dir / "console.log").open("ab") as stdout, (run_dir / "stderr.log").open("ab") as stderr:
        try:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=stdout, stderr=stderr, creationflags=flags)
        except OSError:
            if os.name != "nt":
                raise
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=stdout, stderr=stderr,
                                       creationflags=flags & ~subprocess.CREATE_BREAKAWAY_FROM_JOB)
    record = {"launcher_child_pid": process.pid, "command": command, "run_dir": str(run_dir)}
    (run_dir / "launch.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
