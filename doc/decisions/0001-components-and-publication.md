# ADR 0001: Component Boundaries and Public Repository Partitions

English | [简体中文](0001-components-and-publication.zh-CN.md)

> Historical record: The context and publication status below describe this decision at the time it was made. See [research status](../research_status.md) for the current deployment and evaluation status.

- Date: 2026-09-16
- Status: implemented; awaiting team review
- Related: [Architecture](../architecture.md), [Collaboration boundaries](../collaboration.md)

## Context

The initial deployment placed engineering scripts, simulators, data, weights, environments, and local evidence in one runtime directory.
The team needs to extend the system to other environments and tasks and collaborate on code and writing through GitHub; access to real MP3D scenes is still awaiting a response.

## Decision

1. The committable repository contains only source code, configuration examples, small self-authored diagnostic examples, tools, tests, and reviewed documentation.
2. Compose experiments through Dataset, Backend, and Policy interfaces; the runner does not import specific simulator or model libraries.
3. Policies receive only Task and Observation; task reference answers remain on the environment and evaluation side.
4. Preserve the pinned StreamVLN baseline entry point. Initially label the new interface as a non-benchmark diagnostic; decide whether it can replace the formal entry point after a real R2R comparison is complete.
5. Supply local paths through ignored configuration. Keep runtime assets outside the repository and use separate controlled storage for confidential team collaboration.
6. Maintain publication boundaries through root-directory rules that exclude content by default, commit and push hooks, CI checks, and team review.

## Consequences

The core and two-dimensional diagnostics can run on machines without a GPU, model downloads, or data downloads.
Habitat and StreamVLN remain optional adapter dependencies; adapters must still satisfy the policy's sensor and action-scale conventions.
Publishing code does not automatically grant permission to use or distribute restricted data; a Git clone does not include the full experiment assets.

No remote was configured and no push was made in this change. Before a later push, the team needs to provide the target repository and determine the project license and publication scope of third-party patches.
