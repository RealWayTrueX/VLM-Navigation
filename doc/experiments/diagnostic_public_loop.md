# Historical Model Closed-Loop Diagnostic in a Public Scene

English | [简体中文](diagnostic_public_loop.zh-CN.md)

- Classification: `diagnostic`.
- Protocol tag: `modified_config`; this is not an R2R-CE benchmark.
- Status: the historical run is complete; this page is a sanitized summary.
- Implementation scope: the existing deployment entry point, not an acceptance record for the new `vln_robot` interfaces.
- Evidence ID: `EVID-DIAG-001`. Raw artifacts are retained in internal records and were not published with the public repository.
- Review status: the summary has been checked against existing run records; the team reviewer has yet to be recorded.

## Setup

A public test scene, a manual instruction, and a diagnostic limit of 48 steps, with goal scoring disabled. The robot continuously acquired actual observations, StreamVLN generated actions that were executed in the simulator, and the robot then received new observations. This run used neither prerecorded observation playback nor a scripted policy.

## Observed Results

| Item | Result |
| --- | --- |
| Actions actually executed | 48 |
| Actual model calls | 12 |
| Measured trajectory length | Approximately 8.76 meters |
| STOP output / execution | Neither occurred within the diagnostic limit |
| Termination reason | Reached the diagnostic step limit |
| R2R SR / SPL | Not applicable; not scored |

## Scope of Conclusions

This record supports the conclusion that the existing entry point can run an actual model closed loop in a public three-dimensional scene. It does not support an estimate of R2R success or failure rates. The manual task has no R2R ground-truth goal, and the diagnostic step limit also differs; the absence of STOP alone cannot demonstrate a specific defect in stopping decisions.

The public repository does not include the raw artifacts from this run, so external readers cannot independently recompute the results from this page alone. Members should use the internal evidence index for review. Sanitize new artifacts and verify their permitted sharing scope before presenting them publicly.

The next steps are to record measured diagnostics for the new interfaces separately and complete formal R2R evaluation on authorized scenes. This historical result must not be relabeled as acceptance evidence for the new framework or the formal benchmark.
