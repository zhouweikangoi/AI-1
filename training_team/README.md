# Training and readout reproduction

code/ preserves the pinned teammate training implementation. Full parameters are recorded in *_training_meta.json.

From the package root:

```
python training_team/refit_peer_readout.py --checkpoint model/V72_fp16.pt --data-root <official-data-root> --out refitted_s2gap.npz
```

The final readout uses frozen stage-2 GAP, study mean pooling, train-only StandardScaler and balanced logistic regression, C=0.01, share=0.10. Original research scripts are archived for provenance and retain their original workspace imports. The portable entry point above does not require those imports. Floating backend differences can change final digits; inference uses the frozen model/v72_s2gap.npz.
