# Training

| What | How | Produces (copy to `models/...`) |
|---|---|---|
| Pre-trip road risk (**the artifact shipped in `models/`**) | `python scripts/train_pre_trip_risk_model.py --train-csv train.csv` (about 1 minute) | `pre_trip_risk_model.joblib` + `.meta.json` |
| Pre-trip road risk (analysis: EDA, leakage audit, model comparison) | `train_pre_trip_risk_model.ipynb` | an unconstrained ensemble; use the script for the shipped, monotonic model |
| Dashcam collision classifier | `train_dashcam_collision_classifier.ipynb` (GPU) | `collision_classifier.pt` |
| Incident severity (text) | the team's NLP notebook (`Road_Guardian_NLP_Final`), saved here as `train_incident_severity_model.ipynb` | `improved_nlp.pkl` -> rename to `incident_severity_model.joblib` |

The CV notebook reads labels from `dataset_database.xlsx` (columns are detected automatically; set `CV_FILE_COLUMN` / `CV_LABEL_COLUMN`
if detection fails) or from `Collision/` and `No_Collision/` folders, and it needs a GPU and Internet (pretrained weights).

## Artifact contracts (what the pipeline expects)

* **Pre-trip risk**: joblib dict with `models` (list of regressors), `features`, `risk_thresholds`, `risk_labels`.
* **Dashcam**: `torch.save` dict with `state_dict`, `arch`, `img_size`, `mean`, `std`, `threshold`.
* **Incident severity**: joblib dict with `vectorizer`, `clf`, `offsets`, `classes`, `score_kind` (`"log_proba"` or `"decision"`).
  Text cleaning must match `modules/incident_text/text_cleaning.py`.

Any teammate's notebook can replace ours as long as it writes the same contract. After copying a file into `models/`, run
`python scripts/check_model_artifacts.py`.
