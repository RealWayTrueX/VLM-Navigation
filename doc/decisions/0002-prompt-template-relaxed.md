# ADR 0002: Relax the Fixed-Prompt Rule; Text-Prompt Interventions Run as Separately Reported Arms

English | [简体中文](0002-prompt-template-relaxed.zh-CN.md)

- Status: accepted (lead decision, 2026-10-25); implementation pending
- Author: Claude (project thread "Deep research on memory optimization"), recording the lead's decision
- Date: 2026-10-25
- Related workstream / Issue / PR: [Memory optimization survey](../research/memory_survey.zh-CN.md) (sections 6.2 and 7.2); PR #2 (the survey); the PR that adds this record
- Decision participants: Xin (lead)
- Review status, reviewer, and date: awaiting team review
- Supersedes or is superseded by: none (ADR 0001 is unaffected; this record changes an experiment-protocol convention, not a component boundary)

## Context and constraints

Since the G1 memory counterfactual probe (2026-10-10, branch `online-debug`, `doc/experiments/2026-10-10_g1_memory_probe.md`), every inference-time intervention on the frozen StreamVLN checkpoint has kept the prompt template unchanged: only the content of the eight memory slots (`--memory-mode`) or an external action gate could change. The convention bought two things. Every memory-only or gate-only run is paired with the baseline episode by episode, with the first 32 actions identical (0 mismatches is the project's determinism check), and the paper narrative "mechanism + transferable training-free fix" does not compete with prompt-engineering methods.

The literature survey of 2026-10-22 (sections 3.4 and 6.2) found that the only published training-free intervention on frozen StreamVLN over the full 1,839-episode R2R-CE val_unseen split, ReInsVLN (arXiv 2610.26545, 2026-10-19), works by inserting a fixed "review the retained history and restate the instruction" text at decision calls 2 and 13 (reported SR 55.79 → 64.27; reminder-only 60.96; its own controlled benchmark +2.34 pp with a 95% interval of [−0.99, 5.68]; no STOP, timeout or episode-length statistics). Route2Step (Table 5) appends the current sub-instruction to frozen StreamVLN for +0.6 SR / +1.8 SPL. The lead's proposed design, an external reasoner that feeds text about passed landmarks back to StreamVLN, also needs a text channel. Under the fixed-prompt rule none of this could be run.

Verified constraints: two RTX 4090 only; one full-set run takes about 6.5 h on two GPUs (project record); the baseline is SR 56.28 / SPL 0.5005 / OSR 63.89 with 804 classified failures (140 entered the 3 m circle but stopped wrong, 664 never came near, 82 timed out); a text arm diverges from the baseline from decision call 2 onwards, so the first-32-action identity check cannot be used for it.

## Feasible options

| Option | Conditions for use | Costs and limitations | Evidence |
| --- | --- | --- | --- |
| A. Keep the rule | The paper rests only on memory-slot and gate interventions | Gives up the only +5 pp-class training-free headline in the literature (ReInsVLN reminder-only); the fixed-prompt candidates sum to an estimated +2–5 pp | Survey section 6.2, option A |
| B. Relax the rule; text-prompt interventions run as separately reported arms | Text arms replicate ReInsVLN reminder-only and Route2Step Table 5 on this rig with the post-G1 endpoints; fixed-prompt arms carry the paper's claim | 6.5 h per text arm; a different determinism check is needed; two result tables instead of one | Survey section 6.2, option B (recommended there) |
| C. Relax the rule and make text injection the main method | Maximum headline potential | The paper becomes incremental to ReInsVLN; attribution is hard (ReInsVLN itself calls for content-matched controls); the project's distinctive assets (G1 counterfactuals, timeout and wrong-stop accounting, pre-registered gate endpoints) are diluted | Survey section 6.2, option C |

## Decision and rationale

On 2026-10-25 the lead (Xin) decided to relax the rule ("放开该约束"). From that date, interventions that change the StreamVLN prompt text are permitted on the frozen checkpoint.

Working design, pending the lead's confirmation: option B. Text-prompt arms are a separate arm family, reported in their own table and never mixed into the memory-mode ladder; the fixed-prompt arms (memory-slot controls, STOP-time gates, external verifiers) continue to carry the paper's main claim; text arms serve as controlled replications of related work plus mechanism explanation (does the gain come from fewer wrong stops, fewer timeouts, or earlier "stage registration"?). Moving to option C requires a new ADR.

Rationale: the gap between ReInsVLN's headline (+8.48 pp) and its controlled diagnostic (+2.34 pp with an interval that includes zero) is a question this project can answer with its own protocol, and answering it does not require making text injection the project's method. This follows the survey's recommendation. ADR 0001 (component boundaries, publication partitions) is unchanged.

## Consequences and validation

- Changes to interfaces or experiment protocols: (1) Two arm families. Fixed-prompt arms keep the paired protocol and the first-32-action identity check. Text arms declare the exact injected string(s) and the decision-call indices, versioned in the repository, and use a different determinism check: the same 20-episode subset re-run twice with fixed seeds, used only to confirm determinism, never for interpretation. (2) Every text arm reports the post-G1 endpoints alongside SR / SPL / OSR: timeout rate, SR among stoppers, forced-stop SR, wrong stops after entering 3 m, first-divergence step distribution, paired ΔSR interval and exact McNemar against the baseline. (3) Weights, action parser, 500-step limit, seeds, manifest and scoring stay fixed; only the prompt text at the declared calls changes. (4) An adapter-level injection hook that logs the injected text per call is required before the first text arm runs.
- Migration and compatibility: no existing record changes; the `--memory-mode` ladder (uniform / current / none / foreign / shuffle / oracle, with black / reverse / shuffle seed 1 pending) keeps its protocol. The survey's section 6 candidates 1–7 remain the fixed-prompt arms.
- Verified / to be verified: verified, the literature facts above (survey sections 3.4 and 6.2, with arXiv IDs). To be verified: whether ReInsVLN reminder-only replicates on this rig (expected 60.96 if it does, +4.7 pp over 56.28; a non-replication is itself a finding); whether Route2Step's sub-instruction append replicates with a rule-based sub-instruction split when the M_IA weights are unavailable (declare the deviation); whether an equal-length content-matched control text separates attention effects from content effects.
- Result limitations and conditions for withdrawal: text-arm results are replications under the authors' protocols and cannot be read as this project's mechanism findings unless the post-G1 endpoints move in the predicted direction. If no text arm beats the baseline beyond its paired interval, the text channel stays a related-work replication and the rule is not revisited. If a text arm clearly exceeds all fixed-prompt arms, the lead may revisit option C by a new ADR.
- Follow-up tasks, owners, and evidence links: implement the injection hook and its logging (owner to be assigned by the lead); schedule text arm 1 (ReInsVLN reminder-only) in the policy-GPU idle slot of the survey's weeks 1–2 and text arm 2 (Route2Step sub-instruction append) with the weeks 5–6 block, per the survey's section 7.2; record each run under `doc/experiments/` with the endpoints above.
