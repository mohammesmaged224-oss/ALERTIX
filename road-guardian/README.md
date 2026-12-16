# 🛡️ Road Guardian

**نظام ذكي للتنبؤ بمخاطر الطرق، وتنبيه السائق، والاستجابة الفورية للحوادث.**
مشروع تخرج (DEPI): موديولات ML + CV + NLP + قواعد سلوك القيادة تتجمع في طبقة Fusion واحدة تطلّع **مؤشر خطر (0–100)** مع تفسير لكل قرار، وتنبيه للسائق، وعند تأكيد تصادم عبر عدة إطارات: **تقرير تلقائي + إشعار محاكى** للطوارئ والتأمين، مع **سجل أحداث** وتغذية راجعة من المشغّل.

> A multimodal prototype that predicts road risk, alerts the driver and, when a collision is confirmed over several frames,
> writes an incident report and sends a *simulated* notification to emergency services and insurance.

## What it does

| Stage | Module | Input → Output |
|---|---|---|
| Before / during the trip | **Pre-trip road risk (ML)** | road conditions → risk 0..1 (monotonic: more curvature/speed/darkness never lowers it) |
| Live | **Dashcam collision classifier (CV)** | one frame (or a video, sampled) → collision probability |
| Live | **Driving behavior (rules)** | vehicle measurements (speed, gap ahead, lane offset, braking) → tailgating / lane departure / harsh braking |
| At the incident | **Traffic-impact severity (NLP)** | incident description → severity 1–4 probabilities |
| Always | **Fusion** | all signals → Risk Score 0–100, level, actions, explanation |
| Crash confirmed | **Report + notification + log** | Arabic/English report, simulated e-mail, stored event the operator can mark as a false alarm |

```mermaid
flowchart LR
  C[Road conditions] --> ML[Pre-trip risk · ML]
  F[Dashcam frames / video] --> CV[Collision classifier · CV]
  V[Vehicle measurements<br/>radar · OBD · lane camera] --> B[Behavior rules]
  T[Incident text] --> NLP[Traffic impact · NLP]
  CV --> K[Crash confirmation<br/>2 of the last 3 frames]
  ML --> FU{{Fusion · noisy-OR}}
  CV --> FU
  B --> FU
  NLP --> FU
  K --> FU
  FU --> A[Driver alert]
  FU --> R[Automatic report]
  R --> N[Emergency & insurance notification · simulated]
  FU --> L[(Incident log + operator feedback)]
```

## Quick start

Open a terminal **inside the project folder** (the one that contains `requirements.txt`) and run the commands **one per line**
(`&&` does not work in Windows PowerShell 5).

Windows (PowerShell or cmd):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` once, or use cmd.

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The dashboard runs out of the box with the pre-trip risk model. The dashcam and text models are loaded automatically
if their files exist (see [`models/README.md`](models/README.md)); otherwise the sidebar shows them as *not loaded* and the
fusion works with the sources that are available.

Optional packages: `pip install -r requirements-vision.txt` (dashcam model + video analysis), `pip install -r requirements-dev.txt` (tests, analysis scripts).

## Check that everything works

```bash
python scripts/check_model_artifacts.py        # loads every model file that is present and runs a smoke prediction
python scripts/run_demo_scenarios.py           # replays the 4 demo scenarios in the terminal
python scripts/fusion_sensitivity_analysis.py  # ablation + weight robustness of the fusion (needs requirements-dev.txt)
pytest                                         # 45 tests (needs requirements-dev.txt)
```

## The dashboard

1. **Live scenarios**: four situations replayed through the real pipeline (play button, timeline, optional sound alert).
2. **Try the system**: your own road conditions (real model + what-if curves), your own vehicle measurements (the behavior rules show why), a dashcam image, an incident description, and the fusion on all of it (use several consecutive frames to see crash confirmation).
3. **Video analysis**: upload a dashcam clip; frames are scored by the real CV model and the crash is confirmed over time.
4. **Incident log**: every Danger/Crash decision, with *false alarm / confirmed* feedback.
5. **Architecture and results**: the data flow, the fusion weights, recorded metrics and limitations. A *presentation mode* in the sidebar enlarges the text.

Demo scenarios use the **real** pre-trip model and the **real** behavior rules. Only the dashcam probability (and the scripted text severity)
is scripted, marked *“scripted scenario”* in the app, because the demo has no dashcam video.

## Project layout

```
road-guardian/
├── app/                         Streamlit dashboard (streamlit_app.py, ui_components.py, ui_text.py, styles.css)
├── .streamlit/config.toml       dark theme, hides the Deploy button
├── configs/
│   ├── default.yaml             weights, thresholds, behavior rules, actions, messages (no magic numbers in code)
│   └── demo_scenarios.yaml      the four demo scenarios
├── src/road_guardian/
│   ├── data_contracts.py        dataclasses shared by every module
│   ├── settings.py              loads and validates the YAML
│   ├── modules/
│   │   ├── pre_trip_risk/       feature_engineering.py, risk_model.py              (ML)
│   │   ├── dashcam_vision/      collision_classifier.py                            (CV)
│   │   ├── driving_behavior/    measurement_behavior_detector.py                   (rules)
│   │   └── incident_text/       text_cleaning.py, severity_estimator.py,
│   │                            incident_report_writer.py                          (NLP)
│   ├── fusion/                  risk_fusion_engine.py, crash_confirmation.py, decision_explanation.py
│   ├── emergency_response/      incident_notifier.py (replaceable channel), incident_log.py (SQLite)
│   ├── pipeline.py              modules → fusion → report → notification → log
│   ├── video_analysis.py        frame sampling + pipeline over a video
│   ├── scenarios.py             loads and replays demo scenarios
│   └── application.py           assembles everything, tolerates missing models
├── notebooks/training/          training notebooks + artifact contracts
├── scripts/                     train_pre_trip_risk_model.py, check_model_artifacts.py, run_demo_scenarios.py,
│                                fusion_sensitivity_analysis.py, export_pre_trip_risk_linear_fallback.py
├── models/                      trained artifacts (see models/README.md)
├── reports/                     model_metrics.json, fusion_sensitivity.json/.png
├── docs/                        architecture, fusion design, limitations, model cards
└── tests/                       fusion, behavior rules, contracts, modules, pipeline, video, incident log
```

Set `ROAD_GUARDIAN_HOME` if you install the package somewhere other than the repository folder.

## Results (honest summary)

| Module | Data | Result |
|---|---|---|
| Pre-trip risk | Kaggle Playground S5E10 (**synthetic**) | test R² 0.860, RMSE 0.062, MAE 0.048; 3-level accuracy 79.4% (leaky `num_reported_accidents` removed, monotonic constraints) |
| Traffic-impact severity | US Accidents (Kaggle) | team notebook: test macro-F1 0.796 overall; **per-Source performance not yet measured**, an earlier 5% experiment showed ≈0.60 within sources |
| Dashcam collision | Car Crash / Collision dataset (Kaggle) | *pending: run the training notebook and fill `reports/model_metrics.json`* |
| Driving behavior | none (explicit rules) | thresholds in `configs/default.yaml`; no accuracy claim |
| Fusion | none available | no accuracy claim; tested by ablation and weight robustness (`docs/fusion_design.md`) |

See [`docs/limitations.md`](docs/limitations.md) before presenting any number.

## Data and licenses

* US Accidents (Moosavi et al.): CC BY-NC-SA 4.0, **non-commercial**: this is a learning prototype, not a product.
* Kaggle Playground Series S5E10 and the Kaggle car-crash dataset: follow their Kaggle terms.

## 👥 Team Members

**DEPI Graduation Project – AI & Data Science Track**

- Mohamed Maged
- Amr Samy
- Eslam Adel
- Shahd Elgouhary
- Ahmed Soliman
