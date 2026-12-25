# KNOWN GAPS — what this evidence base does NOT support

> [!NOTE]
> Folder names containing `airc2027` are historical labels. Figure,
> table and section numbers mentioned in these files refer to an unpublished internal write-up
> of this analysis.

> [!NOTE]
> **Update 2026-10-30:** G6/G7/G14 are now addressed — `FINAL_RESULTS_full1077.md` was rewritten
> (causal embodiment-tax framing removed, the 13 flagged edits applied or superseded, "30/10"
> fixed to 3/10) and `SLIDE_FACTS.md` was annotated and moved to `archive/` with the other
> lab-notebook logs. File paths in the entries below that point at root-level status logs
> (`HANDOFF.md`, `SLIDE_FACTS.md`, `AWAY_STATUS.md`, `COMMIT_LEDGER.md`, `RUN_STATUS.md`,
> `ROBOT_TEST_NOW.md`, `BENCHMARK_32GB_CHECKLIST.md`) now resolve under `archive/`. The
> remaining gaps stand as written.

Compiled 2026-08-22, after the sweep completed, by auditing every reported claim in this
repository against the primary data on disk.

The purpose of this file is adversarial: it lists the places where a reviewer can push and the
repository would not hold. Items are ordered by how much damage they do if found by someone
else first. Anything fixed is recorded as fixed, with the commit that fixed it.

---

## RESOLVED during the 2026-08-22 audit

**R1. The analysis code mis-selected the baseline episode set.**
`analyze_sweep.py` subset the 1077-episode baseline by `record_idx < 300`. Benchmark episode
ids are sparse, so that selected 195 of the arms' 300 episodes and scored the missing 105 as
failures — baseline SR 10.0% instead of the true 17.7%. It produced two *significant*
driver-change effects that do not exist. Fixed: the pinned set is now derived from the arm
receipts themselves and verified in `ANALYSIS.md` §0; the corrected baseline reproduces the
pre-registered anchor (17.7 / 31.7 / NE 7.22) exactly. Corrected result: the driver-change
contrasts are **null**, i.e. the sweep reproduced the baseline.

**R2. The code that produced the sweep was never committed.** The `--cam_z` camera override
(the entire height sweep), the SIGTERM wall-timeout handler, and the `-1.0` sentinel exclusion
in the aggregator ran uncommitted for the whole sweep, while `AWAY_STATUS.md` claimed "all
committed + pushed." No pushed commit could reproduce any arm. Fixed in `25f7160`.

**R3. The analysis plan changed without a written amendment.** The pre-registration names
McNemar as the primary test; the sweep used unpaired two-proportion tests. The substitution
was correct (forced by the pre-registration's own determinism gate) but existed only in
`HANDOFF.md`, and `ANALYSIS.md` cited an "AMENDMENT section" that did not exist. Fixed:
Amendments 1 and 2 appended to `PRE_REGISTRATION.md`.

**R4. The pre-registered reproducibility gate was never adjudicated in writing.** The
pre-registration says STOP if stretch@300 fails to reproduce the anchor; the runner proceeded
through nine further arms with no recorded ruling. Fixed: Amendment 2 adjudicates it — it
reproduced (all contrasts null), with the explicit caveat that "no detectable difference at
this power" is not equivalence.

**R5. Environment and model provenance were unrecorded.** No pip freeze, no checkpoint hash,
no dataset hash, and the raw runner log lived only in volatile `/tmp` under a gitignored
extension. Fixed: `receipts/provenance/` and the dataset SHA-256 in `ROBUSTNESS.md` §D.

**R6. A locally modified simulator config was unversioned anywhere.** IsaacLab's PhysX GPU
buffer capacities are reduced to fit the 24 GB card. Fixed: captured as
`receipts/provenance/isaaclab_simulation_cfg.patch` and documented in `ENVIRONMENT.md`, with
the open question (below, G4) stated rather than buried.

---

## OPEN — cannot be closed without re-running compute

**G1. The two root-cause findings have no receipts. This is the most serious open gap.**
`PRE_REGISTRATION.md` asserts:
- *5b:* "50 real VLM queries across 10 episodes, each fed twice, token-diffed, 50/50 identical."
- *5a:* "same pose in two processes -> frames differ, max |diff| 21/255, mean 0.30, 25.68% of
  channels nonzero."

Together these carry the project's most novel claim — *chaotic divergence originates in the
simulator, not the VLM*. Neither has a script, a log, or an output artifact in this repo. The
commit that added them (`fc31cb8`) touched only the markdown. Worse, the one related receipt,
`receipts/prelaunch_suite_report.txt`, records the 5a camera dump as having **failed to produce
PNGs**, and shows only a *single* query pair for 5b, not fifty.

The numbers may well be real — they are too specific to be invented — but they are currently
unverifiable, and the claim is load-bearing. **Do not report 5a/5b numbers until the
probes are re-run and their outputs committed.** Estimated cost ~1 GPU-hour. Until then, the
defensible substitute already exists and is far stronger: `ROBUSTNESS.md` §A quantifies
run-to-run instability over 300 paired episodes (11.0% discordant, kappa 0.58) — but note it
demonstrates *that* the pipeline is non-deterministic, not *where* the nondeterminism
originates. The sim-vs-VLM attribution rests entirely on G1.

**G2. The wall-timeout guarantee was never successfully acceptance-tested.**
`receipts/prelaunch_suite_report.txt` TEST 1 records `wall_timeout marker in log: 0`,
`JSON produced: NONE` — the in-eval SIGTERM handler did not fire under test. The guarantee that
every episode yields a record was in practice delivered by a *second*, runner-side stub writer
in `run_powered_benchmark.sh`, which was never acceptance-tested at all. Two writers with
slightly different schemas both produced records in the shipped dataset (see `ROBUSTNESS.md`
§E: 9 records carry `max_episode_steps = -1`).

Mitigating: the delivered data is clean. All 2,400 episodes produced records, 0 missing across
all ten arms, and all 151 wall-timeout records satisfy the pre-registered spec (`success=0`,
`spl=0`, with 34 legitimately retaining `oracle_success=1`). The mechanism is undocumented and
untested; the outcome is verified. Say so plainly rather than claiming a tested guarantee.

**G3. Height-sweep manipulation checking is weak.** The only receipt confirming that `--cam_z`
actually moved the camera is the `[cam-override]` print line plus a FOV/resolution invariance
check. That receipt's own Trunk-z diagnostic reports a mean of **-1.887 m** against a nominal
0.53 m, which cannot be right in the frame the write-up quotes. No rendered frames were
retained at any height. A reviewer asking "show me the camera was where you say" cannot be
answered from this repository. Cheap fix: dump one frame per height from a fixed pose and
commit the six images.

**G4. Whether the reduced PhysX buffers cause the nondeterminism is untested.** Buffer
capacities are allocation knobs and should not change dynamics — unless one overflows, in
which case PhysX drops contacts silently. This was never tested, and it is a plausible
mechanism for the sim-side chaos in G1. It is a constant across the baseline and every arm
(verified by mtime), so it is not a differential confound between arms, but it may be part of
the causal story the write-up tells about nondeterminism.

**G5. No qualitative evidence exists for any sweep episode.** 2,400 episodes ran; no video and
no sample frames were retained. `receipts/media_index.md` predates the sweep. Nothing supports
a behavioural figure or a failure-mode taxonomy for the sweep itself.

---

## OPEN — documentation-only, closable without compute

**G6. `FINAL_RESULTS_full1077.md` and `SLIDE_FACTS.md` carry a claim the sweep refutes.**
Both state, from an n=10 pilot, that crop "reached but never stopped" and conclude peripheral
FOV is required for arrival recognition. At n=300 the direction inverts: crop converts 69.4% of
reaches into stops vs stretch's 51.1% (`ROBUSTNESS.md` §C). A correction notice has been added
to the head of both files; the bodies are left intact rather than silently rewritten, so the
original claim and its refutation are both on the record. The underlying text still needs a
proper rewrite before reuse.

**G7. `EVIDENCE.md` lists 13 required edits to `FINAL_RESULTS_full1077.md`; none were applied.**
Including a garbled sentence ("scores SR 0/10 ... scores 30/10", line 53) and the wording
`EVIDENCE.md` claim 12 explicitly forbids.

**G8. `HANDOFF.md` cites a "single-pass-equivalent 16.7%" baseline that no file derives.**
If that, rather than 17.7%, was the intended reproducibility target, it changes how the gate in
R4 reads. It needs a derivation or a retraction.

**G9. Multiplicity structure is post-hoc.** `ANALYSIS.md` applies Holm within contrast families,
but the pre-registration never names families, never specifies a correction, and never
designates SR or OS as the primary endpoint. With 22 reported contrasts this is not
recoverable after the fact. The honest framing is that all inference is exploratory.

**G10. Methods facts that live only in code.** The `record_idx = episode_id - 1` mapping and the
sparse-index consequence (now in `episode_index.csv`); the definition of NE as *geodesic*
distance along ground-truth waypoints via KD-tree, not Euclidean; the termination taxonomy,
where **`sim_done` (13-30 episodes per arm) is defined nowhere**; and the fact that
`max_episode_s 120` is *simulation* seconds while `EP_TIMEOUT=900` is *wall-clock* seconds.

**G11. Compute cost is unrecorded.** ~2,400 episodes at ~600 s each is roughly **400 GPU-hours**
for the sweep. `receipts/run_ledger.md`'s "270 GPU-h" covers training only.

**G12. `SWEEP_STATUS.md` records only SR and OS** — no NE, ONE, SPL or path length for any arm.
They are recomputed in `ANALYSIS.md` §1; SPL in particular varies more across arms (7.0-11.2%)
than SR does.

**G13. `h078` is an unacknowledged third same-config replicate.** It is `--cam_z=0.25`, the
config default — identical to stretchA/stretchB apart from episode count. `ANALYSIS.md` §3.3
uses it as the fixed control for the h095 peak without noting the control is itself one draw
from a distribution known to span a couple of points.

**G14. Stale operational docs contradict each other.** `RUN_STATUS.md` announces "REMOTE ACCESS:
NOT REACHABLE OFF-NETWORK — Tailscale not installed"; `AWAY_STATUS.md` and `HANDOFF.md` document
a working Tailscale setup. `SLIDE_FACTS.md` still lists the abandoned 100-episode A/B as "IN
PROGRESS since 07-22."

**G15. The "~24x improvement" headline rests on an ungeneratable baseline.** The v1 SR 0.76%
figure is marked in `EVIDENCE.md` as not on disk and not regenerable. Defensible as "recorded
prior-stack baseline"; not as a measured comparison.

---

## The one-line summary a reviewer should get

The sweep's *primary* claims — ten arms, 2,400 episodes, all transform and height contrasts
null, reproduction of the baseline across a driver change, and aggregate-stable /
episode-unstable non-determinism — are fully backed by committed per-episode data and
re-runnable analysis code. The *secondary* mechanistic claims — where nondeterminism
originates (G1), and peripheral FOV driving arrival recognition (G6) — are not: one has no
receipts, and the other is refuted by the sweep itself.

---

## UPDATE 2026-10-06 — post-sweep tests (commit 04ebeca)

Tests run on the sweep workstation on 2026-10-01 and 2026-10-02, published in
`paper_evidence/airc2027_post_sweep/`, close or narrow some of the gaps above. The text above is left as
written in August.

- **G1, resolved with new receipts.** The July 5a/5b numbers are still unverified, and the reanalysis
  does not use them. In their place:
  - `rendering_diagnosis/DIAGNOSIS.md`, Step 4: two episode starts repeated in fresh processes gave
    bit-identical physics but images that differed, almost all by one level of 255.
  - `rendering_diagnosis/DIAGNOSIS.md`, Step 6: one logged eight-frame query, sent 60 times over three
    model-server sessions, drew one reply.
  - `frame_replay/RESULTS.md`, a test whose plan was committed before it ran: eight diverging episodes, each
    run twice with full logging. The robot state was bit-identical until the first differing reply, and the
    requests differed from the first query on because the rendered frames differed. Each run's request at the
    first differing reply drew that run's reply in 20 of 20 sends under three server conditions. A third run
    fed the first run's saved frames reproduced it exactly. In these eight episodes, rendering differences
    alone caused the divergence.
- **G3, resolved.**
  - Camera heights were measured in dataset entry 0 after the reset warm-up, with the trunk origin 0.497 m
    above the floor (`rendering_diagnosis/DIAGNOSIS.md` §3.5).
  - The robot camera's first frame was re-rendered at all six heights
    (`rendering_diagnosis/images/as_evaluated/robot_camera/`; Fig. 1 of the reanalysis).
  - The −1.887 m Trunk-z diagnostic was not investigated.
  - The same work found a rendering defect: the robot's merged head, arm and logo visuals stay at the spawn
    pose (`DIAGNOSIS.md`).
- **G4, narrowed.** In the frame-replay test, physics was bit-identical between processes given the same
  commands, in all eight episodes (up to 6,001 control steps). The reduced buffers therefore caused no
  run-to-run physics difference there. Whether a buffer ever overflows is still untested.
- **G5, corrected: the videos were kept.** Every episode that was not interrupted left a video (chase
  camera plus the robot camera's history frames): 3,360 across the ten sweep runs and the June run. They
  remain on the workstation (about 65 GB). First frames and video scans are in the private
  NaVILA-Complete-Archive (`12_airc2027_materials/`), and the frame measures used in the reanalysis are in
  `paper_evidence/airc2027_reanalysis/data/`.
- **G13, addressed in the reanalysis** (`paper_evidence/airc2027_reanalysis/`), which uses `h078` as a third rerun (D3) of the default configuration.

---

## UPDATE 2026-12-24: limits of the harness and of the H1 comparison

These points were missing or wrong above. The harness is kept exactly as it ran, so none of this
is fixed in the code.

- **The H1 comparison is not like for like.** The full benchmark scored 18.3%. The published figure
  for the Unitree H1 with a blind walking policy is 24.4%. The two robots do not have the same rule for a
  fall. The public H1 setup ends an episode when the torso touches something or tilts past 0.8 rad
  ([config at `e9d2db1`](https://github.com/yang-zj1026/NaVILA-Bench/blob/e9d2db1/isaaclab_exts/omni.isaac.vlnce/omni/isaac/vlnce/config/h1/h1_matterport_vision_cfg.py#L232-L247)).
  The K1 setup has no contact rule and allows 1.3 rad
  ([K1 config](../paper_evidence/airc2027_code/navila_bench/isaaclab_exts/omni.isaac.vlnce/omni/isaac/vlnce/config/k1/k1_matterport_vision_cfg.py#L290-L308)). So the K1 was scored
  under the looser rule and still scored lower. The weights differ too. My runs used 8-bit weights, so that
  the model fit on one 24 GB card with the simulator. The public model server loads 16-bit weights
  ([server at `e9d2db1`](https://github.com/yang-zj1026/NaVILA-Bench/blob/e9d2db1/scripts/vlm_server.py#L52-L73)).
  On 424 saved requests the two gave the same move 394 times, 92.9%
  ([table](../docs/REPLAY_ARBITER_2026-06-11.md)). What that does to the success rate was not measured.
  I assume the published 24.4% used the public setup and server. I have not confirmed it.
- **The episode loop uses the simulator's exact pose.** It decides that a move is finished from the
  robot's true position and heading
  ([code](../paper_evidence/airc2027_code/navila_bench/scripts/navila_eval_v3.py#L310-L318)). A real robot only has an estimate.
- **Simulated time stands still while the model answers.** The request blocks the simulation loop
  ([code](../paper_evidence/airc2027_code/navila_bench/scripts/navila_eval_v3.py#L565-L574)), so the simulated robot never moves
  on an old answer. A slow answer only uses up the 900 s wall-clock limit. A real robot keeps moving or
  has to wait.
- **A restart only checks that a record file exists**
  ([code](../paper_evidence/airc2027_code/workspace/scripts/run_powered_benchmark.sh#L86)). The evaluator writes the record
  straight to its final name. A kill halfway through that write would leave a broken file. The restart
  would skip it, and the aggregator would count it as a failure and still report 0 missing. This did not
  happen here: all 3,477 records parse.
- **A dead model server would not stop a run.** The runner checks the server only when a setup starts
  ([code](../paper_evidence/airc2027_code/workspace/scripts/run_powered_benchmark.sh#L44-L61)). If the server died in between,
  every later episode of that setup would be recorded as a failure (`vlm_error`) and skipped on
  restart. The sweep has no such record.
- **A picture the model server cannot read becomes a black one.** The server prints one line to its log,
  puts a black picture in its place, and answers
  ([code](../paper_evidence/airc2027_code/navila_bench/scripts/vlm_server_bridge.py#L128-L136)). The episode is then scored
  as normal, and its record does not show it. The public server does the same. The evaluator sends PNG
  files it has just made, so a broken one is unlikely. The server logs of the later replay and rendering
  tests are here, and none of their 1,712 model calls has that line. The server log of the sweep and the
  full benchmark was in `/tmp` and is gone, so for those 3,477 episodes it cannot be checked.
- **A turn of more than about 183 degrees can never be reached.** The evaluator measures a turn as the
  difference between two headings, which is at most 180 degrees. A larger turn would run until its deadline
  or the stall check ends it
  ([code](../paper_evidence/airc2027_code/navila_bench/scripts/navila_eval_v3.py#L367-L401)). The largest turn in the committed
  logs is 45 degrees.
- **A stopped sweep stays stopped, and nobody is told.** The sweep ran in a tmux session. None of the scripts
  starts it again or reports that it has stopped. It stopped on 28 July, at the start of the power cut.
  One record of that morning has a known time: the 223rd of the second setup, at 07:58
  ([list](../paper_evidence/airc2027_reanalysis/data/relabelled_wall_timeouts.csv)). Ten more followed, which at
  about 10 minutes each puts the stop near 10:00. The next line in the
  [log](../SWEEP_STATUS.md) is the restart on 4 August at 15:32. So about 7 of the 24 days were idle. The
  log does not say who or what restarted it, and no script in this repo does that.
- **The change of the main test entered the plan after the sweep.** The plan of 23 July names McNemar's paired
  test. The change to an unpaired test is dated 27 July and is in the status note of that day (R3 above).
  The amendment itself was added to the plan on 22 August, after the last episode ([dated note](PRE_REGISTRATION.md#amendment-1-2026-07-27--primary-test-changed-mcnemar---unpaired-two-proportion)).
  The July note also lists the success rate of the first setup, so `analysis/ANALYSIS.md` is wrong to say
  that no data had been inspected. With McNemar's test nothing is significant either: eight comparisons,
  lowest p 0.08 (`planned_mcnemar` in
  [`audit_v3.json`](../paper_evidence/airc2027_reanalysis/tables/audit_v3.json)).
- **The time estimate in the run log is off.** Line 81 of the runner, `t0=$(SECONDS)`, calls a command
  that does not exist, so the estimate counts from the start of the script. No record is affected.
- **G2 has the two writers the wrong way round.** It says the runner's stub delivered the guaranteed
  records. In the sweep the evaluator's own handler wrote 142 of the 151 records labelled
  `wall_timeout`. The stub wrote 9, the ones with `ended_at_step` = -1.
- **Falls have the wrong final distance.** 193 records end in `sim_done`, a tilt past the limit. The simulator
  had already put the robot back at its start when the distance was read. All 193 are failures either
  way, but NE includes those distances. The true ones were not recorded.
- **The camera-height result has a weak spot.** The rendering defect above drew parts of the robot at its
  start position. At the 1.10 m setting they covered at least a tenth of the camera picture at the first
  query in 133 of the 196 episodes that left a video. At 0.95 m it was 41 of 194
  (`gray_start` in [`corrections_and_gray.json`](../paper_evidence/airc2027_reanalysis/tables/corrections_and_gray.json)).
  The effect on the scores was not measured.

---

## CORRECTION 2026-12-24: 34 of the 151 timeouts had already finished

I published these counts for the 900 s limit: crop 6 of 300 (2.0%), pad 37 of 300 (12.3%), 151 of 2,400
in all. They count records labelled `wall_timeout`, and 34 of those episodes had finished.

- **What the code did.** The evaluator writes the final record, then saves the episode's video. Its
  timeout handler was still active during the save
  ([code](../paper_evidence/airc2027_code/navila_bench/scripts/navila_eval_v3.py#L701-L711)). When the limit hit then, the
  handler wrote the record again as `wall_timeout` with success 0.
- **How it shows.** 32 of the 34 records stop at step 6001, which is the step limit, so the episode was
  over. For all 34 the video exists, and it is only written after the episode ends
  ([list](../paper_evidence/airc2027_reanalysis/data/relabelled_wall_timeouts.csv)).
- **Correct counts.** 117 of 2,400 episodes were cut off (4.9%): crop 3 of 300 (**1.0%**), pad 31 of 300
  (**10.3%**). `python3 receipts/analysis/count_timeouts.py` prints every setup.
- **What changes.** The limit still hit pad far more often than crop. No success was lost: 32 episodes
  had run out of steps without stopping, and the other two ended 3.26 m and 13.30 m from a goal that
  needs 3.0 m. The success rates stay the same.

`SWEEP_STATUS.md`, `analysis/ANALYSIS.md`, `analysis/ROBUSTNESS.md` and the tables and figures in
`paper_evidence/` made from the labels keep the old counts. They are records of what was run.
`paper_evidence/airc2027_reanalysis/` already uses the 117.
