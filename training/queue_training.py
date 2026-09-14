"""Persistent, sequential training queue. This monitor itself uses no GPU packages."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
QUEUE_DIR = ROOT / "out" / "training_queue"


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    try:
        temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
        for attempt in range(6):
            try:
                os.replace(temp, path)
                return True
            except PermissionError:
                time.sleep(0.02 * 2 ** attempt)
    except OSError as error:
        print(f"Queue telemetry write deferred: {error}", flush=True)
    return False


def process_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
        if not handle:
            return ctypes.get_last_error() == 5  # conservatively wait on access denied
        try:
            return kernel.WaitForSingleObject(handle, 0) == 258
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def prerequisite_ready(run_dir, job):
    """Require final status, two successful full evaluations, and the final artifacts."""
    run_dir = Path(run_dir)
    status = read_json(run_dir / "status.json")
    if status.get("state") != "curriculum_passed":
        return False, status.get("state", "not_started")
    try:
        evaluations = [json.loads(line) for line in (run_dir / "evaluations.jsonl").read_text().splitlines() if line]
    except (OSError, ValueError):
        return False, "evaluation_records_unavailable"
    if len(evaluations) < 2:
        return False, "two_passing_evaluations_required"
    for evaluation in evaluations[-2:]:
        if (evaluation.get("stage") != job["final_stage"]
            or evaluation.get("success", 0) < job["pass_rate"]
            or evaluation.get("walking_retention", 0) < job.get("walking_retention", 0)
            or evaluation.get("glitch", 1) != 0):
            return False, "prerequisite_evaluation_not_passed"
    if not all((run_dir / name).is_file() and (run_dir / name).stat().st_size > 0
               for name in ("last.pt", "latest.onnx")):
        return False, "final_checkpoint_or_export_missing"
    return True, "passed"


def detached(command, directory):
    directory.mkdir(parents=True, exist_ok=True)
    flags = 0
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_BREAKAWAY_FROM_JOB
    with (directory / "console.log").open("ab") as stdout, (directory / "stderr.log").open("ab") as stderr:
        kwargs = dict(cwd=ROOT, env=dict(os.environ, PYTHONUNBUFFERED="1", FOR_DISABLE_CONSOLE_CTRL_HANDLER="1"),
                      stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, creationflags=flags)
        try:
            child = subprocess.Popen(command, **kwargs)
        except OSError:
            if os.name != "nt":
                raise
            kwargs["creationflags"] &= ~subprocess.CREATE_BREAKAWAY_FROM_JOB
            child = subprocess.Popen(command, **kwargs)
    write_json(directory / "launch.json", {"child_pid": child.pid, "command": command, "launched_at": time.time()})
    return child.pid


def load_config(path):
    config = read_json(path)
    if not config.get("jobs") or config.get("poll_seconds", 0) < 1:
        raise ValueError("Queue needs jobs and a positive polling interval")
    seen = set()
    previous = None
    directories = set()
    for job in config["jobs"]:
        if job["id"] in seen:
            raise ValueError("Duplicate queue job")
        if not job.get("existing") and job.get("prerequisite") != previous:
            raise ValueError("Each sequential job must depend on the preceding job")
        seen.add(job["id"])
        run_dir = (ROOT / job["run_dir"]).resolve()
        if not run_dir.is_relative_to(ROOT / "out"):
            raise ValueError("Queue run directories must stay inside this workspace's out directory")
        if run_dir in directories:
            raise ValueError("Queue jobs must use distinct output directories")
        directories.add(run_dir)
        for name in ("envs", "eval_envs", "iterations", "max_hours"):
            if not job.get("existing") and job[name] <= 0:
                raise ValueError(f"Invalid {name}")
        previous = job["id"]
    return config


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "training" / "queue.json")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.check:
        print(json.dumps({j["id"]: prerequisite_ready(ROOT / j["run_dir"], j) for j in config["jobs"]}, indent=2))
        return
    if args.background:
        current = read_json(QUEUE_DIR / "status.json")
        if process_alive(current.get("pid")):
            print(f"Queue monitor is already running, PID {current['pid']}")
            return
        if (QUEUE_DIR / "STOP").exists():
            parser.error("Queue STOP file exists; remove it before restarting the queue")
        pid = detached([sys.executable, "-u", "-m", "training.queue_training", "--config", str(args.config.resolve())], QUEUE_DIR)
        print(f"Queue monitor launched, child PID {pid}; status: {QUEUE_DIR / 'status.json'}")
        return
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    lock = (QUEUE_DIR / "queue.lock").open("a+b")
    lock.seek(0, 2)
    if not lock.tell():
        lock.write(b"0")
        lock.flush()
    lock.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("A queue monitor is already running")
    print("Training queue active: " + " -> ".join(j["id"] for j in config["jobs"]), flush=True)
    try:
        while True:
            result = {"pid": os.getpid(), "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "state": "waiting", "jobs": []}
            if (QUEUE_DIR / "STOP").exists():
                result["state"] = "paused"
                write_json(QUEUE_DIR / "status.json", result)
                return
            all_previous_passed = True
            previous = None
            for job in config["jobs"]:
                run_dir = ROOT / job["run_dir"]
                ready, reason = prerequisite_ready(run_dir, job)
                status = read_json(run_dir / "status.json")
                alive = process_alive(status.get("pid"))
                row = {"id": job["id"], "run_dir": str(run_dir), "state": "queued"}
                if ready and not alive:
                    row["state"] = "completed"
                elif status or (run_dir / "launch.json").exists():
                    row["state"] = "running" if alive else "needs_attention"
                    row["detail"] = reason
                    if not status:
                        launch = read_json(run_dir / "launch.json")
                        if process_alive(launch.get("child_pid")):
                            row["state"] = "launching"
                    all_previous_passed = False
                elif all_previous_passed and not job.get("existing"):
                    command = [sys.executable, "-u", "-m", "training.train_contact", "--family", job["id"],
                               "--run-dir", str(run_dir), "--warm-start", str(ROOT / job["warm_start"] if job.get("warm_start") else ROOT / previous["run_dir"] / "last.pt"),
                               "--envs", str(job["envs"]), "--eval-envs", str(job["eval_envs"]),
                               "--iterations", str(job["iterations"]), "--max-hours", str(job["max_hours"]),
                               "--eval-every", str(job.get("eval_every", 100))]
                    pid = detached(command, run_dir)
                    row.update(state="launching", pid=pid)
                    print(f"Started {job['id']} from {previous['id']}, PID {pid}", flush=True)
                    all_previous_passed = False
                else:
                    row["detail"] = f"waiting for {job.get('prerequisite', job['id'])}"
                    all_previous_passed = False
                result["jobs"].append(row)
                previous = job
            if all(j["state"] == "completed" for j in result["jobs"]):
                result["state"] = "completed"
            elif any(j["state"] == "needs_attention" for j in result["jobs"]):
                result["state"] = "needs_attention"
            elif any(j["state"] in ("running", "launching") for j in result["jobs"]):
                result["state"] = "running"
            write_json(QUEUE_DIR / "status.json", result)
            if result["state"] == "completed":
                return
            time.sleep(config["poll_seconds"])
    finally:
        lock.close()


if __name__ == "__main__":
    main()
