# Limitations

1. **Synthetic training data for road risk.** The pre-trip model is trained on Kaggle Playground S5E10; its metrics describe the data generator, not real roads.
   `num_reported_accidents` was excluded because it is derived from the target (R² 0.886 with it vs about 0.86 without).
   The speed limit is in the dataset's units (the dataset does not say km/h or mph).
2. **Low / Medium / High is relative.** The pre-trip labels split the training data into thirds; they are not an absolute danger scale.
3. **Driving behavior is rule-based.** There is no trained behavior model. Real use needs real measurements (radar, OBD-II, lane camera); in the demo they are typed in.
4. **The CV model classifies single frames.** It does not detect or track objects and does not understand video by itself. Frames from one video can look alike: the training notebook groups near-duplicates to limit leakage. Video analysis samples frames and relies on the fusion layer for temporal confirmation.
5. **Text model scope.** It predicts the *traffic impact* (Severity in US Accidents), not injury severity. Description style and the Severity definition differ by data **Source**; a global metric can overstate the content-based skill.
6. **Geographic shift.** US data, Egypt target. Local data is required for a real deployment.
7. **Fusion is expert-weighted.** Its accuracy cannot be reported as a percentage; see `docs/fusion_design.md` for the robustness analysis (the Warning/Danger boundary is weight-sensitive).
8. **Simulated emergency channel.** Nothing is sent to a real service. Driver consent, video retention and privacy are outside the scope of the prototype.
9. **Non-commercial data.** US Accidents is CC BY-NC-SA 4.0.
10. **Pickled models are version-sensitive.** The pre-trip model records the scikit-learn version it was trained with (`pre_trip_risk_model.meta.json`); the app warns on a mismatch and falls back to the linear model if loading fails. Retrain with `scripts/train_pre_trip_risk_model.py`.
