# Contributing

We collaborate through code, experiment records, and documentation. Start with
the [documentation index](doc/README.md), [architecture](doc/architecture.md),
and [research status](doc/research_status.md).

## After cloning

Enable this repository's local checks from the repository root:

```bash
bash scripts/install_hooks.sh
```

This script sets only the current repository's `core.hooksPath`; it does not
change global Git configuration. Git clone does not install these local
settings for new members, so run it after every new clone.

`pre-commit` checks the entire index. `pre-push` checks both the entire index
and all locally reachable history. See [check_publication.py](scripts/check_publication.py)
and [.githooks](.githooks/).

## Contribution workflow

1. Define the scope, owner's display name, and acceptance criteria in `doc/workstreams/<topic>/README.md`.
2. Create a task branch. Identify the owner of existing uncommitted changes before editing shared files.
3. Implement the change and run relevant checks. For documentation, check links, content, and publication scope. For execution changes, check actual behavior and failure paths.
4. Use the [worklog template](doc/worklogs/TEMPLATE.md) to record changes, evidence, limitations, and next steps. Claims about a new interface must come from tests of that interface.
5. Open a PR describing the problem, change, validation commands and results, and unverified areas. Ask another team member to review the evidence and conclusions.

## Documentation languages

The repository homepage and top-level contributor, security, and third-party
pages use English. Team documents, reports, templates, and the integration
guide have an English page at the existing filename and a Chinese companion
named `<stem>.zh-CN.md`. Each pair links to the other language.

Update both versions in the same change. Preserve the same measured values,
commands, evidence references, historical status, and limitations. A shorter
summary is not a replacement for a full translation. Keep Chinese-page links
within the Chinese documentation where a companion exists; code and artifact
paths remain unchanged. See the [documentation index](doc/README.md).

## Code and configuration

Core code lives in `src/vln_robot`. Keep dataset reading, environments, and
policies separate. Put reusable settings in configuration; do not hard-code
machine paths, credentials, or download links in source files.

Document supported component combinations, dependencies, and error behavior.
Update the architecture when contracts or compatibility change. Record major
decisions in an [ADR](doc/decisions/README.md). Changes to the legacy evaluation
bridge must be checked for effects on the original policy, observations, and scoring.

## Experiments and results

- Fix configuration, episode manifests, and randomness before a run; use a separate output directory.
- Label the work as `diagnostic`, `baseline`, or `comparison`, and retain technical errors, missing records, and retries.
- Until a formal R2R run finishes, do not fill in project SR/SPL using Grid, public scenes, or author-reported values.
- Publish sanitized summaries. Keep model weights, real datasets, raw logs, and machine-specific records out of Git. Reviewed demo videos follow the explicit publication exception in [SECURITY.md](SECURITY.md).

## Before committing

```bash
git status --short
git diff --check
git diff --cached --stat
git ls-files doc/internal baseline
python scripts/check_publication.py
python scripts/check_publication.py --staged
python scripts/check_publication.py --history
```

`doc/internal/` and the existing local deployment area must not be tracked.
Ignore rules do not provide confidentiality or synchronization; see the
[collaboration boundary](doc/collaboration.md).

The default check scans publication candidates in the worktree. `--staged`
checks the entire Git index, including previously committed files that remain
tracked. `--history` checks historical file contents reachable from all local
refs. It does not cover remote history that has not been fetched or unreachable objects.

The [CI workflow](.github/workflows/checks.yml) runs core tests and publication
checks after a push or PR. CI runs after upload and cannot prevent the initial
upload of sensitive content. Local checks and human review remain necessary.
Configuring checks is not evidence that a particular change passed; include
its actual results in the PR.

Contribute only material you are entitled to share, and preserve applicable
third-party notices. The team's project license is still undecided. This guide
is not a license grant; see [THIRD_PARTY.md](THIRD_PARTY.md).
