# Project memory (for hand-off between agents)

English | [简体中文](PROJECT_MEMORY.zh-CN.md)

- Last updated: 2026-10-22
- Purpose: any agent or member picking up work reads this page first, then follows the links. It holds conclusions and entry points only; the linked experiment records are authoritative for numbers.
- Upkeep: at the end of each work stage, append one entry to the hand-off log at the bottom (date, branch, what was done, where the evidence is, next step). Keep the English and Chinese versions in sync.

## 1. What the project is

- Course project, intended to be extended into a CVPR submission. Proposal: "Fine-Grained Language Navigation with JEPA-Based Visual Memory and Goal Verification" (2026-09-18): frozen VLM controller + frozen V-JEPA 2.1 memory + instruction checklist + STOP gate.
- Task: VLN-CE. Main benchmark R2R-CE `R2R_VLNCE_v1-3 / val_unseen` (1,839 episodes, 11 MP3D scenes); a second benchmark, LangMap (HM3D, fine-grained goals), is being integrated.
- Baseline model: StreamVLN (upstream commit `e48f6ff`, checkpoint v1-3), frozen inference in Habitat.
- Hardware: deployment server with 2 × RTX 4090 (24 GB); LangMap runs on the Madar HPC (Slurm).
- Repository: `RealWayTrueX/VLM-Navigation`. Owner Xin (GitHub `RealWayTrueX`); the LangMap branch was committed by another member, Boyce Yi. Team documents are bilingual.

## 2. Code layout

| Location | Contents |
| --- | --- |
| `src/vln_robot/` | Generic framework: `contracts.py` (Dataset / Backend / Policy interfaces), `registry.py`, `runner.py`, `cli.py`; backends `grid`, `habitat` (plus `langmap_habitat` on the LangMap branch); datasets `json`, `r2r` (plus `langmap`); policies `scripted`, `streamvln` |
| `integrations/streamvln/` | Pinned formal R2R evaluation: `upstream.lock.json`, `patches/streamvln.patch` (v2 with `--memory-mode` on online-debug), `scripts/run_eval.sh`, `eval_support.py`, `memory_probe.py` |
| `scripts/` | `run_legacy.sh` (staged formal evaluation one/20/200/full), `bootstrap_legacy.py`, `analyze_r2r_failures.py`, `analyze_memory_probe.py`, `check_publication.py`, `build_research_dashboard.py`, and others |
| `doc/` | Architecture, research status, experiment records, ADRs, paper surveys, demo videos, interactive atlas |
| `tests/`, `.github/workflows/checks.yml` | unittest + publication checks (Python 3.9 / 3.12) |

Key design (ADR 0001): the runner does not depend on a specific simulator or model; policies receive only `Task` (episode ID + instruction) and `Observation`, and answers stay on the evaluation side; generic-runner results are always `benchmark: false`, and formal numbers come only from the legacy entry point.

## 3. Branches and status (as of 2026-10-22)

| Branch | Head | Contents | Status |
| --- | --- | --- | --- |
| `main` | `80227d8` (09-17) | Framework, formal R2R baseline, 804-failure analysis, bilingual atlas | Stable |
| `online-debug` | `c312f83` (10-14) | Memory survey and gaps, G1 memory counterfactual code and full results, 10-12 overview | G1 unfinished; **do not merge into main until all 8 modes are done** |
| `LangMap-Integration` | `eddfd3d` (10-15) | LangMap reader, native backend, public-scene GPU acceptance | Draft; based on main, independent of online-debug |

The shared project folder VLM_Robot is a working copy of `online-debug@c312f83` with **uncommitted** additions: `doc/overview/2026-10-14_project_overview.html`, `doc/overview/2026-10-14_shuffle_s0_paired.{json,md}`, plus the local-only `doc/internal/` and `StreamVLN_Ubuntu_Dual4090_Agent_Prompt.md` (server deployment prompt, excluded by `.gitignore`).

## 4. Established results

- **Formal baseline** (09-16): all 1,839 episodes, SR 56.28%, SPL 0.5005, OSR 63.89%, 100% coverage, 0 technical errors, 6.54 h on two GPUs, independent CPU re-scoring passed. See the [baseline record](experiments/2026-09-16_r2r_baseline.md).
- **Failure analysis** (09-17): 804 failures: stop after entering 136, limit after entering 4, stop never entered near 48, stop never entered far 538, limit never entered 78; hindsight stopping upper bound +7.61 pp. See the [failure analysis](experiments/2026-09-17_failure_analysis.md).
- **StreamVLN memory mechanism** (verified in source): KV cache reset every 32 actions; the first generation of each new session receives 8 memory frames (uniform stride `session_start // 8`, 196 tokens each, RGB only); memory enters only at steps 32, 64, …. Training never shows a non-initial window without memory.
- **G1 memory diagnostic** (online-debug, full 1,839 episodes, paired against the baseline):

  | Mode | SR % | ΔSR pp [95% CI] | Limit-hit % |
  | --- | ---: | --- | ---: |
  | uniform (baseline) | 56.28 | — | 4.5 |
  | oracle (diagnostic, uses reference path) | 55.36 | −0.92 [−2.39, +0.65] | 5.2 |
  | shuffle seed 0 | 52.31 | −3.97 [−5.82, −2.17] | 4.4 |
  | foreign (diagnostic) | 44.43 | −11.85 [−13.92, −9.84] | 3.7 |
  | current | 39.53 | −16.75 [−19.20, −14.30] | 18.6 |
  | none | 12.56 | −43.72 [−46.22, −41.11] | 74.8 |

  Conclusions: (1) the policy uses memory **content** and **order** (R2 holds); (2) most of the `none` collapse is a **format effect** (missing memory sentence/slots causes STOP collapse), so `none` is only an upper bound (R1 partly holds); (3) training-free re-selection of own frames has no headroom → **G2 no-go** (R5), and RSI branch B1 is recorded as an expected null. All modes show 0 mismatches before action 32 and 0 technical errors. The 20-episode results pointed the opposite way from the full set; 20-episode runs are now pipeline checks only.
- **LangMap** (10-15): all 9,314 single-goal tasks read identically to the official release; four-task action diagnostic and six-task distance audit done on public scene `00861-GLAQ4DNUx5U`; formal scoring equivalence still to be confirmed.

## 5. Decisions and rules

- Interpretation rules R1–R6 and the 10-12 amendment are in the [G1 experiment record](https://github.com/RealWayTrueX/VLM-Navigation/blob/online-debug/doc/experiments/2026-10-10_g1_memory_probe.md) (online-debug branch). `oracle` / `foreign` are always labeled diagnostic interventions, never methods; the `none` ΔSR must not be described as "the value of memory information"; SR is always reported with limit-hit rate, SR among stoppers, and forced-stop SR.
- `val_unseen` has been inspected in detail, so method development (G3/B2 etc.) must use the train split or an independent development set.
- Any code change alters the run fingerprint and breaks `--resume` of a running experiment; pull and run `bootstrap_legacy.py --upgrade-patch` only between runs.
- Publication boundary: the root is ignored by default and only allow-listed partitions are tracked; never commit weights, scenes, outputs, personal paths, or credentials; run `python scripts/check_publication.py --staged` before pushing; new videos need a pinned path, byte count, and SHA-256. No project license has been chosen yet.

## 6. Next steps (in order)

1. Publish the `shuffle` seed 0 paired analysis (results exist in the shared folder, not committed).
2. Finish `black` → `shuffle` seed 1 → `reverse` (about 6.2 h each on two GPUs; check `black` at about 2 h and report first if the limit-hit rate exceeds 30%).
3. Small analysis changes: mirror subset `memory_critical_successes` (so R4 can discriminate) and `oracle_distinct` (final R5 check).
4. All 8 modes done → combined report `g1_memory_probe_full_v3.*` → mark the experiment record complete → merge into main.
5. Start G3/B2: STOP verification on the frozen policy (frozen Qwen2.5-VL-7B judge called only on STOP), pre-registering the false-STOP count and the false-reject rate on the 1,035 baseline successes; validate offline first on the 416 wrong stops under `current`. G4 (condition-keyed retrieval + verification) proceeds as planned; G5 (offline view re-ID benchmark) is low priority.
6. Paper: outline around two figures, the "ladder + CI" and "outcome categories / dual scoring"; a second checkpoint replication is required.
7. LangMap: complete public-scene acceptance through the project script entry and confirm formal scoring equivalence; fix separate development/comparison lists before attaching a controller.

## 7. How to run

```bash
# Quick checks without a GPU
PYTHONPATH=src python -m vln_robot list-components
PYTHONPATH=src python -m unittest discover -s tests -v
# Server, after configuring .local/paths.env
source scripts/activate.sh
bash scripts/run_legacy.sh --stage full --run-id <id> --gpus 0,1 [--memory-mode <mode>] --foreground
```

Full commands: root [README](../README.md), [StreamVLN integration guide](../integrations/streamvln/README.md), and the "server steps" in the G1 experiment record.

## 8. Key entry points

[Research status](research_status.md) · [Architecture](architecture.md) · [Collaboration boundary](collaboration.md) · [ADR 0001](decisions/0001-components-and-publication.md) · on online-debug: `doc/papers/memory_retrieval/` (survey, G1 review and RSI proposals), `doc/overview/2026-10-12_project_overview.html` · on the LangMap branch: `doc/workstreams/langmap_integration/`

## 9. Collaboration environment notes

- The Claude project "vlm" is bound to this repository and the shared folder VLM_Robot; Xin communicates in Chinese, so reply in Chinese.
- As of 2026-10-22, the project's data connectors (BigQuery, Hex, Atlassian, Amplitude, Definite) all fail to connect; do not depend on them.

## Hand-off log

- 2026-10-22 · Claude (project thread "Project background and shared memory") · branch `claude/project-thread-xlgb2b` · Read main / online-debug / LangMap-Integration and the shared folder; created this file. So far the project chat had only established: user Xin, bound repository VLM-Navigation, shared folder VLM_Robot, data connectors failing to connect. Next steps in section 6.
