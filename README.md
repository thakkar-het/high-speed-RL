# DHAV-Hy high-speed locomotion: team 8914 

One blind (proprioception-only) reinforcement-learning policy for xTerra's DHAV-Hy wheeled-legged quadruped, trained
in simulation with [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp) and rsl_rl PPO.

- **Control rate:** 50 Hz.
- **Input:** 360-d, a 6-frame x 60 history of joint states and IMU (term-major, oldest first; layout in `deploy.yaml`).
- **Output:** 16-d, 12 leg position targets + 4 wheel velocity targets.
- **Actor:** MLP 360 -> 512 -> 256 -> 128 -> 16, ELU (`runners/policy.py`).

## The submitted policy

`final.pt` = step 19 **C75**, `model_1100`: the action-std convergence (method B) of the robustness fine-tune FT1
`model_300`. Mean action std **0.25** in every dimension (organisers' guideline < 0.3).

The pipeline chose `model_1100` automatically among `model_1000` / `model_1100` / `model_1199`. It was the only
candidate that passed every veto against FT1_300 and was strictly better than it
(`logs/convergence/C75/eval/selection.json`). Details: `submission/MODEL_CARD.md`.

`final.pt` is TorchScript. It chains, in order:

1. a zero-command wheel lock;
2. heading hold (gain 2.0; yaw integrated from the gyro, only while moving with a zero yaw command);
3. a command clamp to the trained range (vx -1.5..7.0 m/s, vy ±1.0 m/s, wz ±1.5 rad/s);
4. a lateral-acceleration envelope, |wz| <= 2.943 / |vx|;
5. the actor.

The heading hold's state resets on its own at an episode-start observation (`runners/README.md`).

| file | what it is |
|---|---|
| `final.pt`, `deploy.yaml` | the deployable policy and its interface description |
| `submission/final.pt`, `submission/deploy.yaml` | identical copies (sha256 of `final.pt` starts `6d7166b4`) |
| `submission/final_weights.pt` | the weights only (actor + critic) of `logs/convergence/C75/selected/model_1100.pt` |
| `submission/agent.yaml`, `submission/MODEL_CARD.md` | its PPO / runner config and the model card |

All five files in `submission/` come from the same run (C75, `logs/convergence/C75/selected/`), are written together
by `train/run_all.py --export` (`write_submission`) and were last changed in one commit, with `final.pt` /
`deploy.yaml` at the root.

## Submission checklist (endterm guidelines and the starter repository's contract)

| requirement | where it is met | how it is checked |
|---|---|---|
| `final.pt` at the root, loadable by the runner files | `final.pt`, `runners/policy.py` (`DhavActor`, `load_policy`) | `python runners/policy.py final.pt`; the runner loads `submission/final_weights.pt` into the same architecture (identical weights) |
| TorchScript, joint states + IMU history in the provided layout, 16 outputs at 50 Hz (legs position, wheels velocity) | `final.pt`, `deploy.yaml`, `runners/run_policy.py` | `python scripts/export_final.py --check final.pt` (360 -> 16) |
| starter contract: `submission/{final.pt, final_weights.pt, deploy.yaml, agent.yaml, MODEL_CARD.md}` from one run | `submission/` | `scripts/eval_hs_dhav1w.sh submission/final.pt` in a clean checkout runs to the end |
| one policy, blind, no perceptive input, Raspberry Pi-class compute | MLP 360-512-256-128-16 (~350 k parameters, 1.4 MB) | 0.11 ms per step on one x86 CPU thread |
| everything needed to reproduce: training scripts, env / reward / curriculum / DR code, configs, seeds | `train/`, `configs/`, `xterra_loco/`, `scripts/`; seeds 42 (FT1 3001) | `python train/run_all.py --dry`; re-exporting C75 model_1100 reproduces `final.pt` exactly; `pytest tests/` |
| training curves and logs; simulation results for speed, CoT, push recovery, payload | `logs/` (section "Logs"), `logs/eval/EVALUATION.md` | one continuous TensorBoard run S0 -> C75 |
| robot model, gains and interface unchanged | `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`, `deploy.yaml` | `tests/test_constants_consistency.py`, `tests/test_motor_law_everywhere.py` |
| unknown friction, 10 kg payload with shifted COM, 250 N pushes | domain randomisation and disturbance training (section "Robot and motor model") | evaluation battery (section "Evaluation") |
| sources and licences declared | `licenses/README.md`, technical report | - |
| no machine-specific paths, no personal information | every path is relative to the repository root | `tests/test_self_contained.py` (no `/home/<user>/` path in any tracked file outside `logs/`, `final.pt` included) |

## Reproducing final.pt

**`train/run_pipeline.py` alone is not enough.** It trains only the first 8 of the 20 stages (S0 -> S4V,
`configs/pipeline.yaml`) and stops after S4V without exporting anything. Run directly, it also
trains on the wrong wheels: S0 -> SX were trained on the earlier 40 rad/s wheel plant (`XT_WHEEL_ERA=w40`), and only
`train/run_all.py` sets that. The default is `w35`.

The one command that reproduces `final.pt` from iteration 0 is `train/run_all.py`. It chains four launchers, each
stage warm-starting from the previous stage's `selected/` checkpoint:

| step | launcher | stages | output |
|---|---|---|---|
| 1 | `train/run_pipeline.py run` (`configs/pipeline.yaml`) | S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V | `logs/pipeline/<stage>/` |
| 2 | `train/branches/launch_speedlane.sh` (`configs/branches/<STAGE>.yaml`) | S5A -> S5P -> S6 -> S7 -> S8 -> SX -> SW1 -> SW2 -> S70 -> S75 | `logs/speed6/<NN_stage>/` |
| 3 | `train/branches/launch_finetune.sh` (`configs/branches/FT1.yaml`) | FT1 | `logs/finetune/FT1/` |
| 4 | `train/branches/launch_conv2.sh` (FT1's environment) + evaluation battery + automatic choice | C75 | `logs/convergence/C75/` |
| 5 | `--export` only: evaluation report + `scripts/export_deploy.py` | the last stage (C75) | `final.pt`, `deploy.yaml`, `submission/`, `logs/eval/EVALUATION.md` |
| 6 | `train/branches/tb_sync_final.py` | all | `logs/tensorboard/curriculum` |

### Things to know before reproducing

- **Run `--export` at the end.** Without it nothing writes C75 to `final.pt`.
- **Which checkpoints are fixed and which are chosen.**
  - S0 -> S4V: the pipeline chooses each stage's checkpoint itself from its gates (96 Terrain.py seeds, top 3 gated
    checkpoints), so a rerun can choose differently from the recorded run (S4V `model_3000`).
  - S5A -> FT1: the checkpoint used next is fixed in the `CHAIN` and `FT` tables in `train/run_all.py`.
  - C75: chosen automatically among 1000 / 1100 / 1199 by `train/branches/eval_actionreduction.py select`, with
    vetoes against FT1_300 (std < 0.3, falls <= start + 2, speed, audit, slopes, torque, organiser cells). If no
    candidate passes, the step stops and nothing is exported.
- **S0 pilot check.** At iteration 1000 of S0, the pipeline stops for diagnosis if the command ranges are not
  widening or the episode length is not rising.
- **Seeds.** Seed 42 everywhere except FT1 (3001). Reproducible means the same procedure from the same command, not
  bit-identical weights (GPU nondeterminism).
- **Cost.** About 32 000 PPO iterations at 4096 robots: S0 -> S4V ~26 500, S5A -> S75 3 901, FT1 501, C75 1 200.
  That is roughly 1.5-2 days on one GPU (developed on an RTX 4090 24 GB, 32 CPU threads, 62 GB RAM).
- **CPU workers.** Gates and evaluations run simulation workers on CPU while the GPU trains. Keep `gates.workers` at
  8 (`configs/pipeline.yaml`): 12 gate workers plus training crashed the development PC twice.
- **Raw training runs** go to `logs/him_rsl_rl/mjlab/e2e/dhav1w/` (untracked, large). The finished run is collected
  into its stage folder, and a step whose output already exists is skipped, so an interrupted `run_all.py` resumes.

## Setup

```bash
conda create -n dhav python=3.12 && conda activate dhav
# torch first, from the PyTorch index (ours: torch 2.13.0 + CUDA 13.0; the CUDA 12.8 index stops at torch 2.11).
# Other CUDA versions: https://pytorch.org/get-started/locally/
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
pip install -e .
pip install -r requirements.txt          # mujoco 3.10.0, mujoco-warp, mjlab 1.5.3, rsl-rl-lib 5.4.0, ...
pip install "pytest>=8.0"                # for the tests (also: pip install -e ".[dev]")
OMP_NUM_THREADS=1 python -m pytest -q tests/                 # CPU test suite
OMP_NUM_THREADS=1 python -m pytest -q tests/test_xt_curve.py # one file
python runners/policy.py final.pt                            # final.pt loads, 360 -> 16
```

Notes:

- `requirements.txt` is the known-good set we train and test with (Python 3.12, torch 2.13.0+cu130, mujoco 3.10.0).
  A fresh environment built with the commands above passes `pip check` and the test suite.
- Every script puts this repository first on `sys.path`, so it uses this checkout's `xterra_loco` even if the
  environment has an editable install pointing elsewhere (`tests/test_self_contained.py` checks this).
- No path in the repository is specific to a machine. `train/run_all.py` passes its own interpreter to the shell
  launchers (`XT_PYTHON`). Run on their own, the launchers use `XT_PYTHON`, else `PY`, else `python` on `PATH`, so
  activate the environment first or set:

```bash
export XT_PYTHON=$(which python)
```

- `final.pt` is saved without TorchScript debug source ranges, which would otherwise embed the exporting machine's
  file paths (`xterra_loco/deploy/torchscript.py`). Weights, code and outputs are unchanged.

## Training

All commands are run from the repository root.

```bash
python train/run_all.py --dry          # print the plan and which steps are already done (trains nothing)
python train/run_all.py --from-zero    # move existing outputs to logs/_previous_<timestamp>/, then train everything
python train/run_all.py                # resume: finished steps are skipped
python train/run_all.py --export       # + C75 evaluation report and export to final.pt / deploy.yaml / submission/
python train/run_all.py --export --export-stage FT1    # export an earlier stage (FT1) instead of C75
```

Every invocation, `--dry` included, appends to `logs/run_all.log`. The tracked file holds only the invocations that
trained, selected or exported a stage of this path (section "Logs").

Single stages, as `run_all.py` calls them:

```bash
python train/run_pipeline.py plan      # S0 -> S4V: every stage's resolved command and environment
python train/run_pipeline.py status    # where the S0 -> S4V pipeline is (state in logs/pipeline/state.json)
# speed-6 stage: <run> <config> <anchor_ckpt> <beta> <cmd_max|""> <iters> <cap> <warm_ckpt> [seed]
XT_WHEEL_ERA=w35 bash train/branches/launch_speedlane.sh S75 configs/branches/SW2.yaml \
  logs/speed6/16_S70/selected/model_299.pt 0.25 "" 500 7.5 logs/speed6/16_S70/selected/model_299.pt
# fine-tune: <run> <config> <anchor_ckpt> <beta> <iters> <cap> <warm_ckpt> <seed>
XT_WHEEL_ERA=w35 bash train/branches/launch_finetune.sh FT1 configs/branches/FT1.yaml \
  logs/speed6/17_S75/selected/model_300.pt 0.15 501 7 logs/speed6/17_S75/selected/model_300.pt 3001
# action-std convergence (method B = beta 0.3; method A = beta 3.0)
bash train/branches/launch_conv2.sh C75 logs/finetune/FT1/selected/model_300.pt configs/branches/FT1.yaml \
  xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT 7 logs/pipeline/S4V/carried_ranges.json 1000 1200 0.3 1.0 42
```

Stages S5A -> SX need `XT_WHEEL_ERA=w40`. The launchers set the rest of the environment (`XT_E2E_CONFIG`,
`XT_E2E_CAP`, `XT_CARRY_CURRICULUM`, `XT_ANCHOR_*`, ...). The `CHAIN` / `FT` / `CONV` tables in `train/run_all.py`
hold every stage's config, cap, iterations, warm start, anchor and checkpoint used next.

For a long unattended S0 -> S4V run, `train/launch.sh` installs the pipeline as a systemd user service that survives
logout and reboot and resumes from `logs/pipeline/state.json`:

```bash
loginctl enable-linger $USER           # once, so user services survive logout / reboot
train/launch.sh                        # install + start (also a TensorBoard sync + server on port 6006)
journalctl --user -u xt-e2e -f         # follow it
touch logs/pipeline/STOP               # clean stop after the current checkpoint; delete the file before resuming
```

TensorBoard of the whole path as one continuous run (`Pipeline/stage` marks the stages):

```bash
tensorboard --logdir logs/tensorboard
```

### The curriculum

Each step warm-starts actor and critic from the previous step's selected checkpoint. The command and
domain-randomisation curriculum and the terrain levels carry over; the optimizer and iteration counter reset. From
S2 on, each stage also has a KL anchor to an earlier checkpoint. Old -> new stage names and every log location:
`logs/README.md`.

| # | stage | iterations | checkpoint used next | what it adds |
|---|---|---|---|---|
| 0-7 | S0 -> S1 -> S2 -> S3 -> S4 -> S4S -> S4T -> S4V | ~26 500 | S0 6000, S1 500, S2 1500, S3 1500, S4 1500, S4S 1000, S4T 1500, S4V 3000 | foundation, speed to the wheel limit, corner payload, motor / sensor ADR, forces anywhere, slopes, tilted-gravity slopes, speed cap 6.5 ([docs/CURRICULUM_S0_S4V.md](docs/CURRICULUM_S0_S4V.md)) |
| 8 | S5A | 400 | 399 | dash episodes + speed lane (cap 6.5) |
| 9 | S5P | 400 | 399 | payload-aware critic (critic only) |
| 10 | S6 | 201 | 200 | tall boxes, stumble reflex, impact relaxation, same-side wheel floor |
| 11 | S7 | 400 | 399 | cap 7.0, thigh drive, sustained-torque penalty |
| 12 | S8 | 400 | 399 | sustained-torque / thigh-drive weights retuned |
| 13 | SX | 400 | 399 | tall boxes on all box columns, KL anchor 0.3 to S8 at every command |
| 14 | SW1 | 500 | 300 | 35 rad/s wheels from here: per-robot wheel top speed 35 -> U(33, 35) rad/s over 300 it; reward / command gates 3.01 -> 2.924 m/s; KL anchor 0.2 to SX |
| 15 | SW2 | 400 | 300 | [33, 35] rad/s from step 0, speed / thermal polish, cap 6.5, KL anchor 0.25 to SW1 |
| 16 | S70 | 300 | 299 | the SW2 setup at cap 7.0 ([docs/speed6/REPRODUCE_SX_TO_S75.md](docs/speed6/REPRODUCE_SX_TO_S75.md)) |
| 17 | S75 | 500 | 300 | the S70 setup at cap 7.5, KL anchor 0.25 to S70 |
| 18 | FT1 | 501 | 300 | robustness fine-tune of S75_300: reward group G1 (attitude / CG) x1.4, force ranges frozen at S4V's, wheels weighted toward 35 rad/s, cap 7.0, KL anchor 0.15 to S75_300, seed 3001 ([docs/finetune/FT1.md](docs/finetune/FT1.md)) |
| 19 | C75 | 1200 | chosen automatically among 1000 / 1100 / 1199: 1100 = `final.pt` | action-std convergence of FT1_300, method B: std 1.82 -> 0.25 geometric over 1000 it, then held; KL anchor 0.3 to FT1_300 scaled by the current std; removed policy noise injected into the environment; entropy 0; seed 42 ([docs/convergence/ACTION_STD_CONVERGENCE.md](docs/convergence/ACTION_STD_CONVERGENCE.md)) |

Stages 8-13: [docs/speed6/SPEED6_REBUILD.md](docs/speed6/SPEED6_REBUILD.md).

## Evaluation

```bash
# load checks: TorchScript 360 -> 16, deploy.yaml consistency
python runners/policy.py final.pt && python scripts/export_final.py --check final.pt

# full battery of one checkpoint -> <stage folder>/eval/<tag>/metrics.json (steps whose output exists are skipped):
# Terrain.py broad screen (288 runs, seeds 200+) + 288 fresh runs (seeds 300+) with 10 kg at a corner and random
# per-wheel friction, the same screen with sensors 20 ms late, flat speed probe 0 / 10 kg, deploy audit (~300 checks
# incl. CoT and 250 N pushes / kicks), slopes 15-25 deg, 24 s torque RMS, organiser starter evaluator
python train/branches/eval_ft.py C75 C75_m1100 logs/convergence/C75/selected/model_1100.pt --cap 7.0 --workers 12
python train/branches/eval_ft.py C75 FT1_300 logs/finetune/FT1/selected/model_300.pt --cap 7.0 --workers 12

# report + export (runs the battery on the exported stage and its start if missing, writes logs/eval/EVALUATION.md)
python train/run_all.py --export

# individual tools
python scripts/deploy_audit.py --policy final.pt --actuator-model xterra2026 --workers 8 --out outputs/audit
python train/eval/speed_probe.py final.pt --cmds 5.0 6.0 7.0 --payloads 0 10 --out outputs/speed_probe.json
bash scripts/eval_hs_dhav1w.sh final.pt       # organisers' starter evaluation across the command range

# watch it on the team's Terrain.py course (MuJoCo GUI; needs an absolute path)
XT_ACT_LAW=xterra2026 python train/eval/terrain_view_xt2026.py --model $PWD/final.pt --gamma 1.0
```

Evaluations use the official XTerra leg curve (`XT_ACT_LAW=xterra2026`). Terrain.py is the team's own stress test,
vendored in `third_party/xterra_ultimate_test/` (pinned commit 6f3d298 plus one recorded patch, the 35 rad/s wheels).
`train/README.md` lists the other tools in `train/eval/`, including the sensitivity knobs `XT_ACT_DELAY_MS`,
`XT_OBS_DELAY_TICKS`, `XT_KP_SCALE` and `XT_EFFORT_SCALE`.

### Results

Simulation results of `final.pt` (C75 `model_1100`) from the submission battery (`train/branches/eval_ft.py`),
written by `python train/run_all.py --export` to `logs/eval/EVALUATION.md`. That file also has speed, CoT, push
recovery, lateral / yaw tracking and payload per corner. The FT1_300 column is the same battery, with the same seeds,
on C75's start:

| measure | C75 model_1100 (final.pt) | FT1_300 |
|---|---|---|
| mean action std (organisers: < 0.3) | **0.25** | 1.82 |
| flat speed, command 6.0 / 6.5 / 7.0 m/s, 0 kg (speed probe) | 6.04 / 6.45 / 6.67 m/s | 6.04 / 6.41 / 6.67 m/s |
| flat speed, command 6.0 / 6.5 / 7.0 m/s, 10 kg | 5.71 / 5.91 / 5.67 m/s | 5.70 / 5.91 / 5.66 m/s |
| Terrain.py broad screen, 10 kg at a corner, random wheel friction (288 + 288 fresh runs) | 18 + 12 = 30 falls | 18 + 18 = 36 falls |
| the same screen, every sensor 20 ms late (288 runs) | 100 falls | 110 falls |
| slope battery 15-25 deg | 0 / 72 falls | 0 / 72 falls |
| deploy audit | 277 / 307 checks | 275 / 307 checks |

## Logs

`logs/README.md` maps every stage's current name to its earlier names and says where each log is. In short:

- **One continuous path.** `logs/` holds the runs of the path S0 -> ... -> S75 -> FT1 -> C75 and nothing else:
  `pipeline/<S0..S4V>/`, `speed6/<08_S5A..17_S75>/`, `finetune/FT1/`, `convergence/C75/`. Each stage folder has its
  TensorBoard events, resolved `params/`, console log, and `selected/` (the checkpoint the next stage started from
  and its `params/`). `logs/pipeline/` also has every gate and selection of S0 -> S4V.
- **One TensorBoard run.** `logs/tensorboard/curriculum` is the whole path as one run, from S0 iteration 0 to C75
  model_1100 (iteration 21 313), with `Pipeline/stage` = 0 .. 19. `train/branches/tb_sync_final.py` rebuilds it.
- **Evaluation.** `logs/eval/EVALUATION.md` (speed, CoT, push recovery, lateral / yaw tracking, payload) and its
  evidence files; the batteries of C75's start and candidates are in `logs/convergence/C75/eval/`.
- **FT1** was trained on a second machine (a population-based reward-group search, round 1, member m1). Its console
  log, rebuilt TensorBoard events, parameters and the search's own records (`finetune/FT1/gpu3_r01_m1/`: launch
  command, seed, the search's evaluation and the choice of model_300 over model_500) are kept.
- **Paths inside logged files** are relative to the repository root, whichever machine wrote them; Python
  environment folders appear as `<env>/`, `<conda>/`, `<cache>/`.
- **Not on the path.** Runs of other branches, dry runs and superseded checkpoints (for example the interim C75
  model_1199) are kept outside git in `discarded_logs/` (ignored), so they cannot be mistaken for the path.

## Robot and motor model

All values are in `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`.

- **Legs:** the official XTerra leg curve from iteration 0, tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2),
  0 <= w <= 24.3 rad/s (hip / thigh); knee 2 x tau(2 w); braking = the same curve flipped. Motor noise and effort scale
  are randomised from S3.
- **Wheels:** DC law, 14 N.m, 38.85 rad/s no-load, 35 rad/s actual (3.01 m/s rolling limit). Training samples
  33-35 rad/s per robot from SW1.
- **Fixed constants:** PD gains, efforts, armature, stance, action scales and the collision model are never changed.
  `tests/test_constants_consistency.py` and `tests/test_motor_law_everywhere.py` enforce it.
- **Sim-to-real measures:**
  - per-wheel friction 0.15-1.6, re-sampled during episodes;
  - trunk mass / COM randomisation (up to ~13 kg added, plus a corner lane of 8-12 kg at a ±7 cm corner, 10-16 cm up);
  - motor / sensor / link-mass / damping ADR;
  - pushes, kicks and pulls anywhere on the body;
  - observation noise;
  - tilted-gravity slopes up to 25 deg.

## Novelty: the centre-of-gravity bound on the stroking gait

Above the wheels' rolling limit (3.01 m/s), the extra speed comes from leg strokes on driven wheels. Strokes need leg
freedom, which lets the body's mass swing off its support. Three reward terms bound the whole-robot COM ground
projection against the four-wheel axle rectangle:

- quadratic outside a 7 cm circle around its centre;
- linear in the offset rate;
- a large penalty outside the rectangle.

Formulation: `cg_guard` in `xterra_loco/mjlab/tasks/velocity/mdp/deploy_terms.py`, and the technical report.

## Repository layout

| path | contents |
|---|---|
| `final.pt`, `deploy.yaml` | the policy (TorchScript) and its interface, loadable by `runners/` |
| `runners/` | `policy.py` (architecture and loader, no other repo code needed), `run_policy.py` (50 Hz loop, observation builder from `deploy.yaml`) |
| `train/` | `run_all.py` (the whole curriculum), `run_pipeline.py` (S0-S4V orchestrator with gates), `branches/` (stage launchers, evaluation batteries, TensorBoard rebuild), `eval/` (probes, headless Terrain.py, viewers) |
| `configs/` | `pipeline.yaml` (S0-S4V, gates, selection) and `branches/<STAGE>.yaml` (S5A onwards, FT1) |
| `scripts/` | `mjlab/train.py` (PPO entry point), `export_deploy.py` (TorchScript export), `export_final.py`, `deploy_audit.py`, organiser starter evaluator |
| `xterra_loco/` | environment, rewards, curriculum, domain randomisation, ADR (`mjlab/tasks/velocity/`), KL-anchored PPO and warm start (`mjlab/rl/`), robot assets and constants (`mjlab/assets/dhav1w/`) |
| `logs/` | every training run of the path S0 -> C75 (TensorBoard events, resolved params, console log, selected checkpoint), gates and evaluations; `tensorboard/curriculum/` (one continuous run); `eval/`; `run_all.log`; `README.md` (stage names and log locations) |
| `submission/` | copies of `final.pt` / `deploy.yaml`, the training checkpoint, `agent.yaml`, `MODEL_CARD.md` |
| `docs/` | curriculum design notes (S0-S4V, speed-6, FT1, action-std convergence) and `handover/`, the design notes the configs and code cite |
| `report/` | the technical report, `team8914_technical_report.pdf` |
| `tests/` | `pytest tests/`: constants, motor law, environment, pipeline, export, runner, convergence |
| `third_party/xterra_ultimate_test/` | the team's vendored Terrain.py stress test |

## Sources and licences

Every public paper, codebase and model used is listed with its licence in `licenses/README.md` and in the technical
report. The provided URDF / MJCF and starter code are xTerra's and are not redistributed.
