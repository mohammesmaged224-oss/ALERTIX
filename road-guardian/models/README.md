# Model artifacts

Heavy files are not stored in Git. Each module loads its artifact if it exists and reports clearly if it does not.

| Module | File | Produced by | In Git? |
|---|---|---|---|
| Pre-trip road risk | `pre_trip_risk/pre_trip_risk_model.joblib` | `scripts/train_pre_trip_risk_model.py` | yes (small) |
| Pre-trip road risk (fallback) | `pre_trip_risk/pre_trip_risk_linear_fallback.json` | `scripts/export_pre_trip_risk_linear_fallback.py` | yes |
| Dashcam collision classifier | `dashcam_vision/collision_classifier.pt` | `notebooks/training/train_dashcam_collision_classifier.ipynb` | no |
| Incident severity (text) | `incident_text/incident_severity_model.joblib` | the NLP notebook (rename `improved_nlp.pkl`) | no |

**scikit-learn versions.** A `.joblib` model must be loaded with the scikit-learn version it was trained with
(recorded in `pre_trip_risk_model.meta.json`). On a mismatch the sidebar says so, and if loading fails the app uses the linear fallback.
To rebuild the model with your own version: `python scripts/train_pre_trip_risk_model.py --train-csv train.csv` (about 1 minute).

After copying any file here run `python scripts/check_model_artifacts.py`.

Share the heavy files through GitHub Releases or Hugging Face, and put them in the folders above.
