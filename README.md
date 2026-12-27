# Testing a pretrained navigation model on a simulated humanoid

[NaVILA](https://github.com/AnjieCheng/NaVILA) steers a robot from camera pictures and a written instruction. I recorded 3,477 simulated episodes on a Booster K1 humanoid to see how often it succeeds and how far that score can be trusted. I did not train NaVILA. It is a pretrained model by An-Chieh Cheng and co-authors. I trained the walking policy under it, in simulation only.

| What | Result |
|---|---|
| Success, full benchmark | 18.3% of 1,077 episodes<br>(95% interval 16.1 to 20.7, if episodes were independent) |
| Camera settings compared | No significant difference |
| Same setup, run twice | 33 of 300 episodes disagree |
| Replay of eight other episodes | 960&nbsp;of&nbsp;960 same reply<br>0&nbsp;of&nbsp;912 same image |

Success means stopping within 3 m of the goal. Weighted by path length (SPL) the score is 10.9%. The episodes share 11 scenes, so the real uncertainty is wider than that interval ([why](receipts/analysis/ROBUSTNESS.md)). The benchmark is VLN-CE-Isaac (R2R val-unseen). NaVILA ran with 8-bit weights, on one RTX 3090 shared with the simulator. Everything is simulation unless it says otherwise.

## Changing the camera made no measurable difference

Another 2,400 episodes compared three ways of fitting the picture to the model's square input, and six camera heights. No difference in success was significant ([analysis](receipts/analysis/ANALYSIS.md)). At 80% power, the smallest gap these runs could show is about 9 to 11 percentage points, so a smaller effect could still be there.

The [plan](receipts/PRE_REGISTRATION.md) is older than these episodes. A change of its main test, dated 27 July, was written into it only after the last of them. Neither test finds a significant difference ([details](receipts/KNOWN_GAPS.md#update-2026-12-24-limits-of-the-harness-and-of-the-h1-comparison)).

## Two identical runs disagree on 33 of 300 episodes

The default setup ran twice and scored 15.0% and 16.0%. But 30 episodes succeeded in both, 237 failed in both, and 33 (11.0%) changed.

I took eight other episodes that had split in earlier reruns, ran each one twice, and logged every request and reply ([results](paper_evidence/airc2027_post_sweep/frame_replay/RESULTS.md)):

- In 8 of 8 the robot's state matched exactly until the first reply that differed.
- 16 saved requests, sent 60 times each, always gave the same reply.
- Drawing the same view again never gave the same image, in 912 tries.
- A third run, fed the saved pictures of the first, repeated it exactly.

So in these eight the model and the physics repeated, and the cause points to the renderer. None of them is one of the 33, which may have split for other reasons too.

## The walking policy

NaVILA only names a move, such as "turn left 30 degree". A small network turns that into steps. I trained it with PPO in Isaac Lab, on 4,096 simulated robots in parallel ([configs](paper_evidence/airc2027_code/training_config_model_14498)).

- **Input:** 235 numbers: commanded speed, gait phase, body and joint motion, and last action, over five time steps. No camera.
- **Output:** targets for 12 leg joints, 50 times a second.
- **Reward:** [19 terms](receipts/reward_tables.md), from following the commanded speed to a penalty for a fall.
- **Test:** on a flat floor in the benchmark's simulator it walks at 0.453 m/s when told 0.5, and turns at 0.529 (left) and 0.507 rad/s (right) when told 0.524. A 0.75 m move covers only 0.61 m. It did not fall in five tests of 12 to 30 s ([walking check](paper_evidence/airc2027_post_sweep/walking_check/RESULTS.md)).

An earlier version's feet hit each other. Fine-tuning with one more reward term, for the distance between the feet, stopped that in a second simulator, MuJoCo ([notes](checkpoints/README.md); the log is not here). The [ledger](receipts/run_ledger.md) lists about 22 training runs, rejected ones included.

The policy has only worked in simulation. Its checkpoints and configs are public, its task code is not.

## 18.3% on the K1, 24.4% published for the H1

The published figure is for a Unitree H1, also with a walking policy that does not see the ground. The two are not directly comparable ([why](receipts/KNOWN_GAPS.md#update-2026-12-24-limits-of-the-harness-and-of-the-h1-comparison)):

- My runs used 8-bit weights. The public model server loads 16-bit weights.
- The public H1 setup has a stricter rule for a fall.
- 27 of my 1,077 episodes hit the time limit and got a second try with twice the time ([details](FINAL_RESULTS_full1077.md)). The 2,400 got one try each.

In 751 of the 1,077 episodes the robot never came within 3 m of the goal. In 129 it did, but did not stop there ([counts](receipts/final_metrics_output.txt)).

## How a run works

```mermaid
flowchart TD
    accTitle: One benchmark run
    accDescr: The runner starts one process per episode. The process steps the simulator, asks the model server for moves over TCP, and ends with one JSON record for the analysis.
    R["Runner"] -->|"one per episode"| E["Episode process"]
    E <-->|"steps"| S["Simulator"]
    E <-->|"TCP"| M["Model server"]
    E -->|"at the end"| J["JSON record"]
    J --> A["Analysis"]
```

1. NaVILA-Bench already ran one process per episode. My [runner](paper_evidence/airc2027_code/workspace/scripts/run_powered_benchmark.sh) skips episodes that have a record, stops a process after 900 s, and records a failure if a process dies without a record.
2. The [episode loop](paper_evidence/airc2027_code/navila_bench/scripts/navila_eval_v3.py#L543) runs the simulator (Isaac Sim) and sends eight camera pictures and the instruction to the [model server](paper_evidence/airc2027_code/navila_bench/scripts/vlm_server_bridge.py). It holds the answer as a velocity until the robot has made the move, stalls, or runs out of time.
3. The episode ends with one JSON record. The analysis reads only those, and first [prints whether the setups cover the same episodes](receipts/analysis/analyze_sweep.py#L220-L237).

[How to rebuild the setup](paper_evidence/airc2027_code/README.md#rebuilding-the-runtime-layout).

## The 900 s limit

An episode still running after 900 s of wall-clock time was stopped and counted as a failure. That hit 31 of 300 episodes with black bars around the picture (10.3%), but 3 of 300 with the picture cropped (1.0%).

I first published 37 and 6. A bug in my timeout handling had marked 34 finished episodes as timeouts ([correction](receipts/KNOWN_GAPS.md#correction-2026-12-24-34-of-the-151-timeouts-had-already-finished)).

## Bugs fixed along the way

- **Fall limit.** An episode ended at a tilt of 0.8 rad, which an early walking policy crossed while walking. It is now 1.3 rad ([config](paper_evidence/airc2027_code/navila_bench/isaaclab_exts/omni.isaac.vlnce/omni/isaac/vlnce/config/k1/k1_matterport_vision_cfg.py#L290-L308)).
- **Turns.** The original parser ran every angle except 15, 30 and 45 degrees as 15. It now reads the number ([parser](paper_evidence/airc2027_code/navila_bench/isaaclab_exts/omni.isaac.vlnce/omni/isaac/vlnce/utils/eval_utils.py#L58-L69)).
- **First pictures.** The first request held one real picture and seven black ones. The robot now waits for eight real ones ([code](paper_evidence/airc2027_code/navila_bench/scripts/navila_eval_v3.py#L521-L532)).
- **Wrong baseline.** One join ignored gaps in the episode numbers. It gave a baseline of 10.0% instead of 17.7%, and two effects that do not exist ([R1](receipts/KNOWN_GAPS.md#resolved-during-the-2026-08-22-audit)).

## The job stood still for a week

A [power cut](paper_evidence/REPRODUCTION_CHECK.md) stopped the 2,400 episodes on 28 July 2026, no alarm went off, and they were started again on 4 August. The restart skipped the 533 episodes that had a record and ran the rest ([log](SWEEP_STATUS.md), [code](paper_evidence/airc2027_code/workspace/scripts/run_powered_benchmark.sh#L84-L109)). A dead model server would be worse: the rest of that setup would count as failures and be skipped on a restart ([known gaps](receipts/KNOWN_GAPS.md#update-2026-12-24-limits-of-the-harness-and-of-the-h1-comparison)).

## Check the numbers yourself

Python 3.11 or newer, no GPU, no simulator, a few seconds per command.

```bash
git clone https://github.com/Janga786/k1-navila-research.git
cd k1-navila-research
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 18.3% of 1,077 episodes
python3 aggregate_k1_vision_results.py \
  --measurements-dir receipts/baseline_full_14498 \
  --total-episodes 1077
# every setup of the 2,400 episodes, and the comparisons
python3 receipts/analysis/analyze_sweep.py
# 33 of 300 episodes that disagree
python3 receipts/analysis/analyze_robustness.py
# episodes the time limit cut off
python3 receipts/analysis/count_timeouts.py
```

The two `analyze_` scripts rewrite their reports in `receipts/analysis/`; `git checkout receipts/analysis` puts them back. Those reports, and older ones, still print the first timeout counts (2.0% and 12.3%). Expect small differences (last digits, note order, some intervals by up to 0.2 points), because the episode dataset is not here. [CI](.github/workflows/recompute.yml) runs the same commands.

## The real robot

In May 2026 NaVILA steered a real K1 through two short episodes over a laptop relay, with no teleoperation. The robot's built-in walker did the walking, not my policy, and the episodes were not scored. One is on video: [relay screen](https://janga786.github.io/media/k1-relay-live.mp4), [from the side](https://janga786.github.io/media/k1-walk-to-volleyball.mp4), [what they show](receipts/media/LIVE_EPISODE_RECEIPT.md).

![The K1, on a tether, walks through a lab toward a volleyball](docs/media/k1_walk.gif)

## Limits

- The episode loop uses the simulator's exact robot position, and simulated time stands still while the model answers. Both are easier than a real robot.
- A rendering defect drew parts of the robot at its start position, in view of the camera. At a camera height of 1.10 m they covered at least a tenth of the picture at the first request in 133 of the 196 episodes with a video, and at 0.95 m in 41 of 194. The effect on the scores was not measured ([counts](paper_evidence/airc2027_reanalysis/tables/corrections_and_gray.json), [diagnosis](paper_evidence/airc2027_post_sweep/rendering_diagnosis/DIAGNOSIS.md)).
- One robot, one model, one benchmark split.

The code here is the code that ran, bugs included. More: [known gaps](receipts/KNOWN_GAPS.md), [the source of each claim](EVIDENCE.md), [index of the records](receipts/README.md). Folder names are historical labels.

## Credits and license

Mine: the K1 robot setup, the walking policy, the runner, the model server (with NaVILA-Bench's message format and prompt), the analysis, and changes to the evaluator. Not mine: NaVILA, the [NaVILA-Bench](https://github.com/yang-zj1026/NaVILA-Bench) tasks and evaluator, Isaac Lab, the rsl_rl training library, and Booster's training code, robot and built-in walker.

Built at Fort Lewis College, May to August 2026; the replay and walking tests are from October. Advisor: Dr. Yiyan Li.

[MIT license](LICENSE) for my code and documents. Third-party parts keep their own: [NaVILA-Bench](paper_evidence/airc2027_code/navila_bench/LICENSE), [Isaac Lab](paper_evidence/airc2027_code/isaaclab_fork/LICENSE).
