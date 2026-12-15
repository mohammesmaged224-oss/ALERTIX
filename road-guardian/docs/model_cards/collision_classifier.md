# Model card: dashcam collision classifier

* **Purpose:** probability that one dashcam frame shows a collision. Used frame by frame (or on frames sampled from a video); the fusion layer confirms a crash only across several frames.
* **Model:** pretrained CNN (EfficientNet-B0 by default) with a 2-class head, two-phase fine-tuning, class weights, label smoothing, flip averaging at inference.
* **Data:** Car Crash or Collision Prediction Dataset (Kaggle): ~10k frames, ~80% No_Collision / 20% Collision; labels in `dataset_database.xlsx` (the notebook also supports class folders).
* **Leakage control:** exact duplicates removed (MD5), conflicting duplicates removed, near-duplicate frames grouped (dHash) and split by group; a shortcut audit checks whether image size/file size alone predicts the label; Grad-CAM shows what the model looks at.
* **Threshold:** chosen on validation (max F1 for Collision). The fusion layer uses its own thresholds plus temporal confirmation.
* **Results:** *pending: fill from the training notebook (collision recall, precision, ROC-AUC, confusion matrix, Grad-CAM review).*
* **Not for:** safety-critical use; it does not recognise driving behavior and has no temporal context by itself.
