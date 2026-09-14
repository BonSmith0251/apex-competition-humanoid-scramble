# Training dashboard

Open **http://127.0.0.1:8766** in a browser on this computer.

The monitor runs as a detached, hidden Python process and samples every **60 seconds**.
The page fetches the latest sample every 60 seconds. Closing the page or this chat
does not stop monitoring. It runs until stopped or Windows restarts; it does not
automatically start after reboot.

Start it, or check whether it is already running, from the repository root:

```powershell
python -m training.monitor --background --interval 60 --port 8766
```

No additional dependencies are required. The server listens only on loopback and
reads the existing queue and training output. It allocates no training GPU memory.
Port 8765 is used by another application on this machine; leave that service running.

Click any curriculum card to inspect its evaluations, stage progress, checkpoints,
and training budget. Charts show success/failure/retention, distance or arm contact
and box movement, GPU utilization, and optimizer update time. Evaluation graphs use
optimizer updates on the horizontal axis because those records have no timestamps.
Hover over a point for its values and stage. Lines break at stage changes.

The ETA estimates the **remaining update/time budget**, not skill mastery. Initially
it uses optimizer timings without evaluation overhead. After three minutes of
observations, it uses recent wall-clock progress, including evaluation pauses. It
is capped by the configured time limit. A curriculum can pass early; an exhausted
budget can also leave it incomplete. Update budget percentage is not skill progress.

Telemetry files are in `out/training_monitor/`:

- `status.json`: monitor PID, URL, refresh interval, last sample time.
- `snapshot.json`: latest dashboard data; also available at `/api/status`.
- `history.jsonl`: the latest 1,440 samples (about 24 hours at the default interval).
- `index.html`: a copy of the page; use the HTTP URL for live data.
- `console.log`, `stderr.log`, `launch.json`: background process diagnostics.

The maintained page source is `training/monitor.html`; the server reads it on each
page load. Training failures and stale data remain visible. Historical trainer
tracebacks alone are not treated as a current failure; the monitor checks process
liveness and current status. Checkpoint paths are displayed without exposing an
arbitrary filesystem download endpoint.

Verification:

```powershell
python -m unittest training.test_monitor
```
