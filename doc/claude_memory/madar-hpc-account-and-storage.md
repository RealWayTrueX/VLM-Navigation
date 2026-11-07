# madar-hpc-account-and-storage

*feedback note* · Which Slurm account and directory to use on KU Madar HPC for the VLM-Navigation course project, and the no-touch rule for the group directory

On Madar, submit jobs with `--account=<account>`. `<group-dir>` is the research group's directory (PI's funded project, ~2 TB shared quota); `<work-root>` is the user's own folder, named after them, and is the ONLY place to work. Never create, modify, reuse or clean anything else in `<group-dir>` (other members' `workspace`, `zsc`, `hf_home`, `.cache`, triton/vllm/uv caches) — use our own caches, and avoid even broad `find` scans over other members' directories.

**Why:** the user said (2026-10-27) "<account> 用这个，目录是组内的项目，有2T,除了我们自己的项目，不要动其他人的工作", then clarified "<group-dir> 这是课题组的目录,<work-root>只能在这里面工作，fangming是我自己创建的文件夹，fangming是我的名字".

**How to apply:** every sbatch/srun gets `--account=<account>`; point HF/pip/conda/torch caches and TMPDIR under `<work-root>/` (the repo's `scripts/activate.sh` does this from `.local/paths.env`); run micromamba with a private HOME (setup_env.sh does) because it otherwise writes `~/.conda/environments.txt` and micromamba 2.9 has no switch to stop it. Watch total usage against the 2 TB group quota. See [madar-ssh-shell-gotchas](madar-ssh-shell-gotchas.md) and [git-commit-identity](git-commit-identity.md).
