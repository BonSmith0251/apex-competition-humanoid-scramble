"""Local, read-only training dashboard; standard library only, no GPU allocation."""
import argparse
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import uuid
from urllib.request import urlopen

from training.queue_training import ROOT, detached, process_alive, read_json, write_json

OUTPUT = ROOT / "out" / "training_monitor"
TEMPLATE = ROOT / "training" / "monitor.html"


class LocalServer(ThreadingHTTPServer):
    # Windows SO_REUSEADDR can bind an occupied port and misroute requests.
    allow_reuse_address = False

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def json_lines(path):
    """An incomplete last line must not hide the preceding evaluations."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    result = []
    for line in lines:
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                result.append(value)
        except ValueError:
            continue
    return result


def modified(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, deque)):
        return [clean(v) for v in value]
    return value


def gpu_status():
    try:
        output = subprocess.run([
            "nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, check=True).stdout
        values = output.splitlines()[0].split(",")
        result = {"name": values[0].strip()}
        for key, value in zip(("utilization", "memory_used_mb", "memory_total_mb", "temperature_c", "power_w"), values[1:]):
            try:
                result[key] = float(value.strip())
            except ValueError:
                result[key] = None
        return result
    except (OSError, subprocess.SubprocessError, IndexError) as error:
        return {"error": str(error)}


def budget_eta(status, args, started, now, history, job_id, alive):
    """Budget estimate, never a prediction of when a skill will be learned."""
    updates = status.get("completed_updates", 0)
    limit = args.get("iterations")
    result = {"update_limit": limit, "seconds": None, "basis": "unavailable", "seconds_per_update": None}
    if not alive or status.get("state") != "training" or not limit:
        return result
    candidates = [p for p in history if p.get("job_id") == job_id and p.get("pid") == status.get("pid")
                  and (started is None or p["time"] >= started) and 180 <= now - p["time"] <= 1800
                  and p.get("updates", updates) < updates]
    if candidates:
        first = candidates[0]
        seconds_per_update = (now - first["time"]) / (updates - first["updates"])
        result["basis"] = "Recent wall-clock pace, including evaluations"
    else:
        seconds_per_update = status.get("last_update_seconds")
        result["basis"] = "Optimizer pace; evaluation overhead not yet measured"
    if seconds_per_update and seconds_per_update > 0:
        result["seconds_per_update"] = seconds_per_update
        result["seconds"] = max(0, limit - updates) * seconds_per_update
        if started and args.get("max_hours"):
            result["seconds"] = min(result["seconds"], max(0, started + args["max_hours"] * 3600 - now))
        result["estimated_end"] = now + result["seconds"]
    return result


def collect_job(job, queue_job, now, history):
    directory = (ROOT / job["run_dir"]).resolve()
    if not directory.is_relative_to(ROOT / "out"):
        raise ValueError("Run directory must be inside out/")
    status = read_json(directory / "status.json")
    configs = sorted(directory.glob("config_*.json"), key=lambda p: p.stat().st_mtime)
    config = read_json(configs[-1]) if configs else {}
    args = config.get("args", job)
    evaluations = json_lines(directory / "evaluations.jsonl")
    alive = process_alive(status.get("pid"))
    raw = status.get("state", "not_started")
    if raw == "curriculum_passed":
        state = "completed"
    elif raw == "audit_complete":
        state = "baseline_measured"
    elif raw == "pilot_passed":
        state = "pilot_completed"
    elif raw in ("training", "initializing", "auditing", "evaluating"):
        state = "running" if alive else "needs_attention"
    elif raw == "not_started":
        state = queue_job.get("state", "queued")
    else:
        state = "needs_attention"
    last_write = modified(directory / "status.json")
    started = modified(configs[-1]) if configs else None
    artifacts = []
    for name in ("last.pt", "latest.onnx", "recovery.pt", "best.pt", "starting_actor_comparison.json", "audit_report.json", "episodes.jsonl"):
        path = directory / name
        if path.is_file():
            artifacts.append({"name": name, "bytes": path.stat().st_size, "modified": modified(path)})
    current_stage = next((s for s in config.get("curriculum", []) if s.get("name") == status.get("stage")), {})
    evaluation = status.get("last_evaluation") or (evaluations[-1] if evaluations else {})
    return {"id": job["id"], "state": state, "status": status, "alive": alive,
            "status_modified": last_write, "status_age_seconds": max(0, now - last_write) if last_write else None,
            "run_dir": str(directory), "args": args, "stages": config.get("curriculum", []),
            "current_stage": current_stage, "last_evaluation": evaluation, "evaluations": evaluations,
            "pass_rate": current_stage.get("pass_rate", job.get("pass_rate")),
            "retention_target": job.get("walking_retention"), "artifacts": artifacts,
            "eta": budget_eta(status, args, started, now, history, job["id"], alive)}


class Monitor:
    def __init__(self, interval, port, launch_token=None):
        self.interval = interval
        self.port = port
        self.launch_token = launch_token
        self.lock = threading.Lock()
        self.snapshot = {}
        self.history = deque(json_lines(OUTPUT / "history.jsonl")[-1440:], maxlen=1440)
        self.stop = threading.Event()

    def sample(self):
        now = time.time()
        config = read_json(ROOT / "training" / "queue.json")
        audit = read_json(ROOT / "training" / "no_hand_24m.json")
        config["jobs"] = config.get("jobs", []) + audit.get("jobs", [])
        queue = read_json(ROOT / "out" / "training_queue" / "status.json")
        queued = {j["id"]: j for j in queue.get("jobs", [])}
        jobs = [collect_job(j, queued.get(j["id"], {}), now, self.history) for j in config.get("jobs", [])]
        gpu = gpu_status()
        active = next((j for j in jobs if j["state"] == "running"), None)
        point = {"time": now, "gpu": gpu}
        if active:
            point.update(job_id=active["id"], pid=active["status"].get("pid"),
                         updates=active["status"].get("completed_updates", 0),
                         update_seconds=active["status"].get("last_update_seconds"))
        self.history.append(clean(point))
        snapshot = clean({"sampled_at": now, "sampled_at_iso": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                          "interval_seconds": self.interval, "monitor_pid": os.getpid(),
                          "launch_token": self.launch_token,
                          "queue": dict(queue, alive=process_alive(queue.get("pid"))),
                          "jobs": jobs, "gpu": gpu, "history": self.history})
        with self.lock:
            self.snapshot = snapshot
        write_json(OUTPUT / "snapshot.json", snapshot)
        # Bounded persistence: the latest 1,440 minute samples, including across monitor restarts.
        temp = OUTPUT / "history.tmp"
        temp.write_text("".join(json.dumps(p, allow_nan=False) + "\n" for p in self.history), encoding="utf-8")
        os.replace(temp, OUTPUT / "history.jsonl")
        write_json(OUTPUT / "status.json", {"pid": os.getpid(), "url": f"http://127.0.0.1:{self.port}",
                                            "sampled_at": now, "interval_seconds": self.interval})

    def loop(self):
        while not self.stop.is_set():
            begin = time.monotonic()
            try:
                self.sample()
            except Exception as error:
                # A telemetry error never controls or interrupts a trainer.
                print(f"Monitor sample failed: {error}", file=sys.stderr, flush=True)
            self.stop.wait(max(1, self.interval - (time.monotonic() - begin)))


def handler_for(monitor):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                payload, mime = TEMPLATE.read_bytes(), "text/html; charset=utf-8"
            elif path == "/api/status":
                with monitor.lock:
                    payload = json.dumps(monitor.snapshot, allow_nan=False).encode()
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--launch-token", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.interval < 1:
        parser.error("Provide a valid port and positive refresh interval")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.background:
        current = read_json(OUTPUT / "status.json")
        if process_alive(current.get("pid")):
            print(f"Monitor already running: {current.get('url')} (PID {current['pid']})")
            return
        token = uuid.uuid4().hex
        command = [sys.executable, "-u", "-m", "training.monitor", "--port", str(args.port), "--interval", str(args.interval), "--launch-token", token]
        pid = detached(command, OUTPUT)
        for _ in range(30):
            try:
                with urlopen(f"http://127.0.0.1:{args.port}/api/status", timeout=1) as response:
                    status = json.load(response)
                    if status.get("launch_token") == token:
                        print(f"Monitor running at http://127.0.0.1:{args.port} (PID {status['monitor_pid']}), updates every {args.interval}s")
                        return
            except (OSError, ValueError):
                pass
            if not process_alive(pid):
                break
            time.sleep(0.5)
        raise SystemExit(f"Monitor did not become ready. See {OUTPUT / 'stderr.log'}")
    monitor = Monitor(args.interval, args.port, args.launch_token)
    server = LocalServer(("127.0.0.1", args.port), handler_for(monitor))
    # Also leave a discoverable HTML artifact beside the server's persisted telemetry.
    (OUTPUT / "index.html").write_bytes(TEMPLATE.read_bytes())
    monitor.sample()
    worker = threading.Thread(target=lambda: (monitor.stop.wait(args.interval) or monitor.loop()), daemon=True)
    worker.start()
    print(f"Dashboard listening on http://127.0.0.1:{args.port}; PID {os.getpid()}", flush=True)
    try:
        server.serve_forever()
    finally:
        monitor.stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
