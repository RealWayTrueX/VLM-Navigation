# Security and sensitive material

The public repository contains shareable code and sanitized documentation.
Do not commit credentials, tokens, private emails, server access details,
private download links, raw environment dumps, restricted data, or logs and
screenshots containing such information.

`doc/demos/2026-09-16/` contains eight reviewed research videos under an explicit,
limited binary exception. The publication checker pins their paths, byte
counts, and SHA-256 hashes, checking the original bytes in the worktree, index,
and history. New videos require review of the footage, metadata, purpose, and
source terms before the exact allowlist is updated. Changing `manifest.json`
alone does not permit a file. Other videos, raw scenes, and weights remain excluded.

## Internal material

`doc/internal/` and existing local deployment records should remain ignored by
Git. Ignore rules do not provide encryption, access control, or synchronization.
Use a team private repository or controlled storage for internal material that
must be shared. See the [collaboration boundary](doc/collaboration.md).

## Scope of publication checks

Use [scripts/check_publication.py](scripts/check_publication.py) for worktree
candidates, `--staged` for the entire index, and `--history` for all locally
reachable Git history. Content scanning finds known risk patterns; it cannot
replace human review of text, screenshots, data, and sharing permissions.

Run `bash scripts/install_hooks.sh` after every new clone to enable this
repository's pre-commit and pre-push checks. The installer changes only local
Git configuration. Hooks can be bypassed and are not installed automatically
on other members' computers.

[CI](.github/workflows/checks.yml) runs core tests and publication checks to
catch omissions. It runs after upload, so it cannot prevent sensitive material
from first entering the remote repository. If a leak is found, follow the
response steps below even if CI fails.

## Reporting issues

The project has not published a dedicated private vulnerability-reporting
channel. For issues involving credentials, access, or exploitable details,
contact a maintainer through an existing controlled team channel. Do not put
sensitive material in public issues or PRs. If no private channel exists,
first send a contact request without vulnerability details.

For ordinary bugs without sensitive content, follow the
[contribution guide](CONTRIBUTING.md) and provide a minimal reproduction using
synthetic inputs or samples confirmed to be shareable. Do not attach raw private logs.

## If sensitive material is committed

1. Stop further distribution and notify a maintainer with the appropriate access.
2. Revoke or rotate any credentials through the issuing service. Deleting text does not make exposed credentials safe again.
3. Maintainers should identify affected commits, branches, artifacts, and exposure before coordinating history cleanup or artifact withdrawal.
4. Review ignore rules and generation scripts, and document the fix without repeating the sensitive details.

Do not independently rewrite shared history or delete other people's records.
New `.gitignore` rules do not remove material already present in Git history.
