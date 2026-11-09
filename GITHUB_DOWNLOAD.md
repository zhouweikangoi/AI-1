# Download this final model package

This branch is a snapshot of `compliance_team_eva_final`. All 77 source package files are preserved byte for byte; Python bytecode caches are excluded. See `github_snapshot_manifest.json` for the complete source file hashes.

Model checkpoints, including the upstream pretraining copies, use Git LFS. Clone with Git LFS installed:

```powershell
git lfs install
git clone --single-branch --branch model/final-eva-trainval-20261109 https://github.com/zhouweikangoi/AI-1.git AI-1-eva-final
cd AI-1-eva-final
git lfs pull
```

For the leaderboard, upload `submission.csv` from this branch. For model verification, use the matching model, code, pipeline and declaration files from the same branch. The GitHub web source ZIP may contain LFS pointers; a clone followed by `git lfs pull` retrieves the full weights.

Official train and valid both participated in the final training. The post-merge valid AUC is a training-fit diagnostic and must not be reported as held-out validation performance. Architecture, fusion weights, readout hyperparameters and EVA's fixed training endpoint were chosen before merging valid.

The local three-round average is 34.2474 ms per image on an RTX 5060 Laptop; actual T4 verification is still pending.
