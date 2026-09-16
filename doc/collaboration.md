# Public and Internal Collaboration Boundaries

English | [简体中文](collaboration.zh-CN.md)

The public repository contains shareable code, designs, and reviewed research summaries. `doc/internal/` is a local directory for internal materials and must be excluded by the repository's ignore rules.

## Where Materials Belong

| Content | Location | Sharing method |
| --- | --- | --- |
| General designs, templates, and sanitized experiment summaries | Public subdirectories of `doc/` | Git commits with team review |
| Workstreams and public progress updates | `doc/workstreams/`, `doc/worklogs/` | Git commits |
| Machine-specific operation records, restricted discussions, and internal evidence indexes | Local `doc/internal/` | Keep locally; use a team private repository or access-controlled shared drive when sharing is needed |
| Existing full deployment records | Local `baseline/docs/` | Keep in their original location; do not add to public Git history |
| Weights, scenes, datasets, raw logs, and videos | Data or runtime storage authorized for the team | Share according to the actual permissions for the data and artifacts |
| Credentials, tokens, and private access URLs | A credential-management location approved by the team | Never include in public documents or commit records |

**`.gitignore` only affects Git's handling of untracked files.** It is neither encryption nor access control, and it does not automatically synchronize internal materials between members. Cloning the repository does not give you another member's `doc/internal/`. Sharing confidential materials requires a separate private repository or shared drive with member-level access controls.

Files already tracked by Git also do not disappear when a new ignore rule is added. See the [security notes](../SECURITY.md) for handling accidental commits.

## Everyday Collaboration

1. State the goal, task boundaries, and acceptance criteria in the workstream README; avoid having two people change the same interface without coordination.
2. Update the worklog at each milestone handoff: what was done, where the evidence is, what it does not yet establish, and who acts next.
3. Link code changes to their workstream through commits or PRs; use ADRs to record the reasons for design choices.
4. Fix the comparison protocol before running experiments. Preserve failures and technical errors, not just successful results.
5. Attach only sanitized summaries to public commits. Use stable evidence IDs to refer to the internal index, without including private storage locations or access URLs in public records.

## Pre-Commit Checks

```bash
git status --short
git check-ignore -v doc/internal/README.md
git ls-files doc/internal baseline
git diff --cached --stat
git diff --cached -- doc/ CONTRIBUTING.md SECURITY.md THIRD_PARTY.md
```

The internal directory should match an ignore rule, and `git ls-files doc/internal baseline` should list no restricted files. If this is not the case, correct the staged content first; do not bypass isolation with `git add -f`.

When reviewing public records, check for local account names, server addresses, absolute paths, private email addresses, tokens, signed download URLs, and raw logs. Check images, captions, terminal screenshots, and filenames too; they can expose the same information.

## Review Status

Use the statuses "Draft / Awaiting review / Reviewed / Needs revision" consistently. A "Reviewed" record should include the reviewer's display name, date, and the scope of evidence reviewed. This status does not mean the experiment succeeded or the formal benchmark is complete.
