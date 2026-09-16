# Experiment: `<title>`

English | [简体中文](TEMPLATE.zh-CN.md)

## Identity and status

- Author: `<display name>`
- Date: `<YYYY-MM-DD and time zone>`
- Experiment ID / run ID: `<public identifier>`
- Category: `<diagnostic / baseline / comparison>`
- Status: `<planned / running / completed / partially completed / blocked>`
- Workstream: `<relative link>`
- Review status: `<draft / awaiting review / reviewed / revision required>`
- Reviewer and date: `<display name, date, or to be filled in>`

## Question and predefined protocol

- Question answered by this experiment: `<one specific question>`
- Expectation and falsification conditions: `<how to determine that the expectation did not hold>`
- backend / dataset / policy: `<actual combination>`
- Benchmark, version, and split: `<if not applicable, state the source of the diagnostic task>`
- Episode manifest identifier and hash: `<fixed before observing results>`
- Seed and sampling method: `<state the sampling unit and scene coverage>`
- Observations, actions, STOP, and maximum steps: `<retained and changed items>`
- Deviations from the formal protocol: `<none, or list each modified_config item>`
- Sole changed factor in a comparison: `<not applicable, or state explicitly>`

## Reproducible settings

- Code commit and local patch identifiers: `<commit / patch hashes>`
- Relative configuration path and hash: `<exclude absolute server paths>`
- Model source and pinned revision: `<actually used; exclude private access links>`
- Environment identifier and necessary dependency versions: `<sanitized summary>`
- Execution command: `<use relative paths or generic placeholders>`
- Evidence identifiers for raw artifacts: `<register in the internal index>`
- New-interface test status: `<not tested / tested, with links to the relevant evidence>`

## Results and coverage

| Planned episodes | Attempted | Valid completions | Technical errors | Unexecuted / missing | Retries |
| --- | --- | --- | --- | --- | --- |
| To be filled in | To be filled in | To be filled in | To be filled in | To be filled in | To be filled in |

Record deduplication rules, termination reasons, metric definitions, units, and denominators. State which stages are included in timing and how GPU memory was measured. Explain why SR/SPL is unmeasured or inapplicable when relevant. If reporting confidence intervals, state the method and limitations due to correlated samples from the same scene.

## Evidence, conclusions, and limitations

- Observed facts: `<link to tables or evidence identifiers>`
- Inferences: `<separate from facts>`
- Result limitations: `<task, sample, protocol, technical errors, or scope of unpublished evidence>`
- Conclusions these results do not support: `<for example, treating a diagnostic as a formal benchmark>`
- Next steps: `<specific tasks, owners' display names, and completion criteria>`
