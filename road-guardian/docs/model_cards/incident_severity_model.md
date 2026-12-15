# Model card: incident traffic-impact severity (text)

* **Purpose:** estimate how strongly an incident affects traffic (1 minimal … 4 severe) from its text description; supplies P(severity ≥ 3) to the fusion and the traffic-impact line of the report.
* **Model:** TF-IDF (1–2 grams) + Logistic Regression with per-class offsets tuned on validation; outputs class probabilities.
* **Data:** US Accidents (Kaggle), `Description` → `Severity`; exact and (clean text, severity) duplicates removed.
* **Reported results (team notebook):** test macro-F1 0.796, accuracy 0.932 on ~612k rows. Weakest class: Severity 1 (F1 ≈ 0.57).
* **Known issue:** description style and the Severity definition vary by data **Source**. In an earlier 5% experiment the macro-F1 *within* each source was ≈0.60 vs ≈0.73 overall, so the overall number likely overstates content-based skill. **Measure per-source performance before quoting it.**
* **Scope:** Severity here is traffic impact, not injuries.
