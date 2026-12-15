# Model card: pre-trip road risk

* **Purpose:** estimate the accident risk (0..1) of a road segment from its conditions, before and during a trip.
* **Input:** road type, lanes, curvature, speed limit (dataset units), lighting, weather, time of day, holiday, school season, signs, public road.
* **Model:** scikit-learn HistGradientBoosting regressor on engineered features (indicators and interactions) with **monotonic constraints**: risk never decreases when curvature, speed, darkness or bad weather increase. A linear model on the same features (stored as JSON) is the fallback.
* **Data:** Kaggle Playground Series S5E10, ~518k rows (514k after deduplication), **synthetic**. Duplicates removed before the split; 70/15/15 split; the final model is fitted on train + validation; test evaluated once. Built by `scripts/train_pre_trip_risk_model.py`.
* **Leakage control:** `num_reported_accidents` removed (predicting it from the target-augmented features raises R² from 0.08 to ~0.18, so it is an outcome, not a cause). `id` dropped.
* **Test results:** R² 0.860, RMSE 0.062, MAE 0.048. Low/Medium/High (terciles): accuracy 79.4%, macro-F1 0.797. Linear fallback: R² 0.858. An unconstrained ensemble reached R² 0.865: the constraints cost 0.005 R² in exchange for sensible what-if curves (checked by tests).
* **Not for:** real-world risk statements without local validation. The Low/Medium/High labels are relative to the training data.
