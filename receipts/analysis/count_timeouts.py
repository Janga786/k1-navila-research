#!/usr/bin/env python3
"""Count how many episodes the 900 s limit really cut off, per setup.

A record labelled "wall_timeout" is not always an interrupted episode. The evaluator wrote the
final record and then the episode's video, with its timeout handler still active. When the limit
hit during the video, the handler wrote the finished record again, as a timeout.

relabelled_wall_timeouts.csv lists those records. Their video exists, and a video is only written
after the episode has ended. The records alone show most of it: a run stops at step 6001, the
step limit, so a "timeout" at step 6001 had already finished.

Usage: python3 receipts/analysis/count_timeouts.py     (standard library only)
"""
import csv, glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SWEEP = os.path.join(HERE, "..", "sweep_measurements")
LIST = os.path.join(HERE, "..", "..", "paper_evidence", "airc2027_reanalysis", "data",
                    "relabelled_wall_timeouts.csv")

finished = {(r["run_dir"], r["record_idx"]) for r in csv.DictReader(open(LIST))}
total = {"episodes": 0, "labelled": 0, "finished": 0, "at_limit": 0}

print("setup         episodes  labelled  finished  cut off")
for folder in sorted(glob.glob(os.path.join(SWEEP, "*"))):
    setup = os.path.basename(folder)
    files = glob.glob(os.path.join(folder, "*.json"))
    labelled = done = 0
    for path in files:
        record = json.load(open(path))
        if record["term_reason"] != "wall_timeout":
            continue
        labelled += 1
        done += (setup, os.path.basename(path)[:-5]) in finished
        total["at_limit"] += record["ended_at_step"] == 6001
    cut = labelled - done
    print(f"{setup:13} {len(files):8}  {labelled:8}  {done:8}  {cut:3} ({100 * cut / len(files):.1f}%)")
    total["episodes"] += len(files)
    total["labelled"] += labelled
    total["finished"] += done

cut = total["labelled"] - total["finished"]
print(f"{'all':13} {total['episodes']:8}  {total['labelled']:8}  {total['finished']:8}  "
      f"{cut:3} ({100 * cut / total['episodes']:.1f}%)")
print(f"{total['at_limit']} of the {total['labelled']} labelled records stopped at step 6001, the step limit")
