# madar-ssh-shell-gotchas

*reference note* · Non-obvious behaviours of the Madar HPC login node that break remote one-liners, file syncs and job scheduling

Facts found on 2026-10-27 while porting VLM-Navigation to Madar ([madar-hpc-account-and-storage](madar-hpc-account-and-storage.md)):

- The login shell installs `trap 'log2syslog' DEBUG`; an ssh one-liner that starts with `set -e` exits 1 before running anything. Child scripts (`bash script.sh`, sbatch jobs) don't inherit the trap, so `set -e` inside scripts is fine.
- No conda, no CUDA toolkit and no NVIDIA driver on the login node; GPUs (8x H200 per node, 9 nodes, partition `gpu`, max 3 days) only in jobs. The `interactive` partition (1x L40S) is restricted to account rcadmin.
- The project file system is NFS: rsync's temp-file rename left stat-less (`-?????????`) entries once; use `rsync -rlpt --chmod=u+w --no-g --no-o --inplace` (also keeps the setgid group `<account>`). Read-after-write races appear in timing-based tests.
- The GPU partition is often fully allocated: 1-GPU jobs waited ~10 h (estimated) on 2026-10-27, yet M0 actually started after ~5 h and its resubmission within minutes; estimates are pessimistic.
- System libstdc++ is GCC 11 (GLIBCXX ≤ 3.4.29). pip Torch (`RUNPATH $ORIGIN`) loads it before any conda lib, so conda-forge's libLLVM-14 (numba ← quaternion ← Habitat) fails with "GLIBCXX_3.4.30 not found". Fixed 2026-10-28 by an `LD_PRELOAD` of `$VLN_ENV_PREFIX/lib/libstdc++.so.6` in both HPC checkouts' `.local/paths.env` (guarded against duplicates; not in the run fingerprint). The file preflight, CPU harness and unit tests never import Habitat after Torch, so only a real GPU job (M0) exposes it.
- Pending jobs whose `afterok` parent failed sit in `DependencyNeverSatisfied` (no auto-cancel); `scontrol update JobId=N Dependency=afterok:NEW` re-points them and keeps their submit time.
- habitat-sim writes its C++ log lines to stdout, not stderr. `srun --jobid=N --overlap` runs a probe inside a running job on its node (fails once the job has ended).
- Node gpu-0912-04 is faulty for this workload: both failing M0 attempts (5 s/step, silent SIGABRT) ran there; on gpu-0911-03 the same code did 0.20 s/step with identical actions. Submit with `--exclude=gpu-0912-04` (pending jobs: `scontrol update JobId=N ExcNodeList=gpu-0912-04`). A pinned probe (job 1510006) was queued to confirm.
- Mesa llvmpipe EGL fails on GPU compute nodes (it tries the GPU's DRM node first); it works where no GPU is visible: the login node and the CPU nodes of partition `prod` (AMD EPYC 9655, 192 cores, 1.46 TB RAM, often idle). On 2026-10-29 CPU renders matched the H200 frames to PSNR 44.6 dB median, so offline view rendering and CPU judge inference run there.
- In a remote one-liner, `A && cat > f && B &` backgrounds the whole AND-list with stdin from /dev/null, so the file comes out empty; write files in the foreground, then start the background job separately.
- Stranded GPUs: an H200 on a node with fewer than 8 free CPUs is skipped by 8-CPU jobs; a job asking for 3 CPUs is backfilled onto it at once (2026-10-29: same actions as with 12 CPUs, 20% slower). Other users' 1–2-CPU GPU jobs with fair-share priority ~4,000 (ours ~2,050) compete for these slots.
- `du -sh <work-root>` hangs for minutes (NFS, many files); `df -h` on the project file system is instant, `lfs quota` does not apply.
- `sacct` can lag badly (2026-11-02: it showed finished jobs as PENDING/RUNNING and returned no state for a just-finished job), which made a chain stop falsely. Chains should check result files, not sacct states; `squeue` was reliable.


Lowering the time limit of pending jobs with `scontrol update JobId=N TimeLimit=...` moves them forward: 45 minutes instead of 1 hour let LightNav shards start hours ahead of the scheduler's estimate.
