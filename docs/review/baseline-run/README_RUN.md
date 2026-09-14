# Baseline run on Humanoid Box Scramble v0.1.5 (round seed 1)

Policy: `walker22_from_baseline.onnx` = the repository's upstream baseline (Unitree's stock G1
flat-ground walker, `baseline/baseline.onnx`, obs[104]/action[12]) wrapped bit-exactly into this
course's obs[136]/action[22] contract. The wrapper gathers the 104 parkour-layout channels out of
the 136-float observation (dropping the 10 arm angles, 10 arm velocities, 10 arm actions and the
2 hand rays) and pads the 12 leg actions with 10 zeros, so the arms hold their default pose.
This is what `tools/make_walker22.py` builds from motion.pt; here it is built from the ONNX
already in the repo because the Unitree checkout could not be fetched offline.

Evaluation: `tools/local_eval.py -n 12 --max-steps 2000 --seed 1` (the fixture's shape),
in-process on a host (no containers), MuJoCo 3.12.0, onnxruntime 1.29.0, 2026-09-12.

Result: raw_score 0.2872 (stdev 0.041 over 12 instances), 0 completed, mean furthest 13.2 m,
8 timeouts / 4 falls. The walker cannot see boxes; it walks the 8 m apron and stalls against the
first clutter it meets around 12 m, or falls when wind pushes it into a box.

Files:
  scores_seed1.json                 suite summary
  instances_seed1.json              per-instance rows (wind, reason, distance, steps, score)
  history_seed1/instance_NN.json    replayable histories (env/history.py format, 25 Hz)
  replay_best_instance00.mp4        instance 0, 17.36 m, timeout at 40 s
  replay_best_instance04.mp4        instance 4, 16.96 m, timeout at 40 s
  replay_worst.mp4                  instance 5, 11.92 m, fell at 15 s
  still_best_30s.jpg                frame from instance 0 at 30 s
Replay any instance: PYTHONPATH=. python tools/replay.py history_seed1 -i N
