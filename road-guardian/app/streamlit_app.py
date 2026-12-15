"""Road Guardian dashboard (Streamlit).

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import functools
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "app"))

import ui_components as ui  # noqa: E402
from ui_text import OPTION_LABELS, TEXT  # noqa: E402

from road_guardian.application import build_application  # noqa: E402
from road_guardian.data_contracts import (  # noqa: E402
    DashcamAnalysis, IncidentContext, InputSource, RiskLevel, RoadConditions, VehicleMeasurements,
    LIGHTING_CONDITIONS, ROAD_TYPES, SPEED_LIMITS, TIMES_OF_DAY, WEATHER_CONDITIONS,
)
from road_guardian.fusion.decision_explanation import explain_decision  # noqa: E402
from road_guardian.modules.driving_behavior.measurement_behavior_detector import (  # noqa: E402
    MeasurementBehaviorDetector, time_headway_seconds,
)
from road_guardian.modules.incident_text.incident_report_writer import SOURCE_LABEL_AR, SOURCE_LABEL_EN  # noqa: E402
from road_guardian.modules.pre_trip_risk.risk_model import sensitivity_curve  # noqa: E402
from road_guardian.pipeline import FrameInput  # noqa: E402
from road_guardian.scenarios import load_demo_scenarios  # noqa: E402

SOURCE_ORDER = ("road_context", "collision_vision", "driving_behavior", "reported_incident_text")


# =========================================================================== cached resources
@st.cache_resource(show_spinner=False)
def get_application():
    return build_application()


@st.cache_resource(show_spinner=False)
def get_scenarios():
    return load_demo_scenarios()


@st.cache_resource(show_spinner=False)
def run_scenario(_application, scenario_id: str):
    """Replays a scenario through a fresh pipeline (frame history and e-mail cooldown start clean)."""
    scenario = next(s for s in get_scenarios() if s.scenario_id == scenario_id)
    return _application.new_pipeline().analyze_sequence(scenario.frames)


@functools.lru_cache(maxsize=2)
def alert_sound(urgent: bool) -> bytes:
    return ui.make_alert_beep_wav(urgent)


# =========================================================================== small helpers
def section_title(text: str) -> None:
    st.markdown(f'<div class="rg-section">{text}</div>', unsafe_allow_html=True)


def option_labels(kind: str, lang: str):
    labels = OPTION_LABELS[lang][kind]
    return lambda value: labels.get(value, str(value))


def play_alert(level: str, enabled: bool) -> None:
    if not enabled or level not in (RiskLevel.DANGER.value, RiskLevel.CRASH.value):
        return
    sound = alert_sound(level == RiskLevel.CRASH.value)
    try:
        st.audio(sound, format="audio/wav", autoplay=True)
    except TypeError:  # older Streamlit without autoplay
        st.audio(sound, format="audio/wav")


def measurement_items(measurements: VehicleMeasurements, t) -> list:
    headway = time_headway_seconds(measurements)
    gap = f"{measurements.gap_to_vehicle_ahead_m:.0f} {t['unit_m']}" if measurements.gap_to_vehicle_ahead_m is not None else t["no_vehicle_ahead"]
    items = [(t["m_speed"], f"{measurements.speed_kmh:.0f} {t['unit_kmh']}"), (t["m_gap"], gap)]
    if headway is not None:
        items.append((t["m_headway"], f"{headway:.2f} {t['unit_s']}"))
    items.append((t["m_offset"], f"{abs(measurements.lane_offset_m):.2f} {t['unit_m']}"))
    items.append((t["m_decel"], f"{measurements.deceleration_mps2:.1f} {t['unit_decel']}"))
    return items


def build_signal_cards(result, t, rtl: bool) -> list:
    cards = []
    pre = result.pre_trip_risk
    if pre is not None:
        cards.append(ui.signal_card_html(t["sig_pre_trip"], f"{pre.risk:.2f}", pre.risk_label, pre.source.value, t["source_" + pre.source.value], rtl))
    else:
        cards.append(ui.signal_card_html(t["sig_pre_trip"], t["unavailable"], "", "scenario_script", "", rtl, dimmed=True))

    dash = result.dashcam
    if dash is not None:
        cards.append(ui.signal_card_html(t["sig_collision"], f"{dash.collision_probability:.2f}", "", dash.source.value, t["source_" + dash.source.value], rtl))
    else:
        cards.append(ui.signal_card_html(t["sig_collision"], t["unavailable"], "", "scenario_script", "", rtl, dimmed=True))

    behavior = result.driving_behavior
    if behavior is not None:
        value = t["behavior_names"][behavior.label] + (f" ({behavior.confidence:.1f})" if behavior.label != "none" else "")
        caption = t["behavior_metric"][behavior.metric].format(v=behavior.metric_value) if behavior.metric and behavior.label != "none" else ""
        cards.append(ui.signal_card_html(t["sig_behavior"], value, caption, behavior.source.value, t["source_" + behavior.source.value], rtl))
    else:
        cards.append(ui.signal_card_html(t["sig_behavior"], t["unavailable"], "", "scenario_script", "", rtl, dimmed=True))

    text = result.incident_text
    if text is not None:
        cards.append(ui.signal_card_html(t["sig_text"], f"{text.predicted_severity} · {t['impact_names'][text.predicted_severity]}",
                                         f"P(sev≥3) = {text.probability_of_high_impact:.2f}", text.source.value, t["source_" + text.source.value], rtl))
    else:
        cards.append(ui.signal_card_html(t["sig_text"], t["unavailable"], "", "scenario_script", "", rtl, dimmed=True))
    return cards


def render_decision_panel(result, t, lang: str, rtl: bool, settings, measurements=None, sound: bool = False) -> None:
    decision = result.decision
    level = decision.level.value
    level_label = settings.user_interface.risk_level_labels[lang][level]
    message = settings.user_interface.driver_messages[level][lang]

    gauge_col, signals_col = st.columns([1, 1.5])
    with gauge_col:
        st.markdown(ui.risk_gauge_html(decision.risk_score, level, level_label, t["out_of"],
                                       settings.fusion.warning_threshold, settings.fusion.danger_threshold), unsafe_allow_html=True)
        st.markdown(ui.driver_alert_html(level, t["driver_alert"], message, rtl), unsafe_allow_html=True)
        play_alert(level, sound)
    with signals_col:
        section_title(t["signals_title"])
        cards = build_signal_cards(result, t, rtl)
        top, bottom = st.columns(2), st.columns(2)
        for column, card in zip([top[0], top[1], bottom[0], bottom[1]], cards):
            with column:
                st.markdown(card, unsafe_allow_html=True)
        if measurements is not None:
            st.markdown(f'<div class="rg-note">{t["measurements_title"]}</div>', unsafe_allow_html=True)
            st.markdown(ui.measurement_chips_html(measurement_items(measurements, t), rtl), unsafe_allow_html=True)

    labels = SOURCE_LABEL_AR if lang == "ar" else SOURCE_LABEL_EN
    by_key = {c.source_key: c for c in decision.contributions}
    rows = [(labels[k], by_key[k].score_points, by_key[k].available) for k in SOURCE_ORDER]
    if decision.crash_override_points >= 0.5:
        rows.append((t["crash_rule_label"], decision.crash_override_points, True))
    left, right = st.columns(2)
    with left:
        section_title(t["contributions_title"])
        st.markdown(f'<div class="rg-note">{t["contributions_hint"]}</div>', unsafe_allow_html=True)
        st.markdown(ui.contribution_bars_html(rows, t["unavailable"], rtl), unsafe_allow_html=True)
    with right:
        section_title(t["explain_title"])
        st.markdown(ui.explanation_html(explain_decision(decision, lang), rtl), unsafe_allow_html=True)


def render_report_and_notification(result, notification, crash_in_scenario: bool, t, lang: str, rtl: bool) -> None:
    left, right = st.columns(2)
    with left:
        if result.report is not None:
            section_title(t["report_title"])
            text = result.report.text_ar if lang == "ar" else result.report.text_en
            st.markdown(ui.report_card_html(text, result.report.fields, rtl), unsafe_allow_html=True)
    with right:
        if notification is not None:
            section_title(t["email_title"])
            st.markdown(ui.email_preview_html(notification.recipients, notification.subject, notification.body,
                                              notification.status, t["email_sim_note"], rtl), unsafe_allow_html=True)
            if not notification.delivered:
                st.error(t["email_failed"])
            with st.expander(t["email_payload"]):
                st.json(notification.payload)
        elif crash_in_scenario:
            section_title(t["email_title"])
            st.caption(t["no_notification_yet"])


def render_timeline(results, offsets, index: int, t, settings) -> None:
    levels = [r.decision.level.value for r in results]
    crash_indices = [i for i, level in enumerate(levels) if level == RiskLevel.CRASH.value]
    section_title(t["timeline_title"])
    st.markdown(f'<div class="rg-note">{t["timeline_hint"]}</div>', unsafe_allow_html=True)
    st.markdown(ui.timeline_svg([r.decision.risk_score for r in results], levels, offsets, index,
                                crash_indices[0] if crash_indices else None, settings.fusion.warning_threshold,
                                settings.fusion.danger_threshold, t["seconds"]), unsafe_allow_html=True)


# =========================================================================== tab: scenarios
def render_scenario_frame(scenario, results, index: int, t, lang: str, rtl: bool, settings, sound: bool) -> None:
    result = results[index]
    render_decision_panel(result, t, lang, rtl, settings, scenario.frames[index].measurements, sound)
    if len(results) > 1:
        render_timeline(results, scenario.frame_offsets_seconds, index, t, settings)
    notification = next((r.notification for r in results[: index + 1] if r.notification is not None), None)
    crash_in_scenario = any(r.decision.level == RiskLevel.CRASH for r in results)
    render_report_and_notification(result, notification, crash_in_scenario, t, lang, rtl)


def render_scenarios_tab(application, t, lang: str, rtl: bool, settings, sound: bool) -> None:
    scenarios = get_scenarios()
    by_id = {s.scenario_id: s for s in scenarios}
    chosen = st.radio(t["choose_scenario"], list(by_id), format_func=lambda i: by_id[i].title[lang], horizontal=True, key="scenario_choice")
    scenario = by_id[chosen]
    direction = "rtl" if rtl else "ltr"
    st.markdown(f'<div class="rg-note" dir="{direction}">{scenario.description[lang]}</div>', unsafe_allow_html=True)

    results = run_scenario(application, chosen)
    count = len(results)
    index, play = count - 1, False
    if count > 1:
        index = st.select_slider(t["frame"], options=list(range(count)), value=count - 1,
                                 format_func=lambda i: f"{scenario.frame_offsets_seconds[i]} {t['seconds']}", key=f"frame_{chosen}")
        play = st.button(t["play"], key=f"play_{chosen}")

    placeholder = st.empty()
    if play:
        for i in range(count):
            with placeholder.container():
                render_scenario_frame(scenario, results, i, t, lang, rtl, settings, sound)
            time.sleep(0.9)
    else:
        with placeholder.container():
            render_scenario_frame(scenario, results, index, t, lang, rtl, settings, False)


# =========================================================================== tab: try the system
def read_conditions(t, lang: str) -> RoadConditions:
    left, middle, right = st.columns(3)
    with left:
        road_type = st.selectbox(t["road_type"], ROAD_TYPES, index=0, format_func=option_labels("road_type", lang), key="try_road_type")
        lanes = st.selectbox(t["lanes"], [1, 2, 3, 4], index=2, key="try_lanes")
        speed = st.selectbox(t["speed_limit"], list(SPEED_LIMITS), index=3, key="try_speed")
    with middle:
        lighting = st.selectbox(t["lighting"], LIGHTING_CONDITIONS, index=1, format_func=option_labels("lighting", lang), key="try_lighting")
        weather = st.selectbox(t["weather"], WEATHER_CONDITIONS, index=1, format_func=option_labels("weather", lang), key="try_weather")
        time_of_day = st.selectbox(t["time_of_day"], TIMES_OF_DAY, index=2, format_func=option_labels("time_of_day", lang), key="try_time")
    with right:
        curvature = st.slider(t["curvature"], 0.0, 1.0, 0.5, 0.05, key="try_curvature")
        holiday = st.checkbox(t["holiday"], value=False, key="try_holiday")
        school = st.checkbox(t["school_season"], value=False, key="try_school")
        signs = st.checkbox(t["road_signs"], value=True, key="try_signs")
        public = st.checkbox(t["public_road"], value=True, key="try_public")
    conditions = RoadConditions(road_type=road_type, num_lanes=int(lanes), curvature=float(curvature), speed_limit=int(speed),
                                lighting=lighting, weather=weather, time_of_day=time_of_day, holiday=holiday, school_season=school,
                                road_signs_present=signs, public_road=public)
    st.session_state["conditions"] = conditions
    return conditions


def render_pre_trip_what_if(model, conditions: RoadConditions, t, lang: str, rtl: bool) -> None:
    prediction = model.predict(conditions)
    st.markdown(ui.mini_gauge_bar_html(prediction.risk, t["predicted_risk"],
                                       f"{prediction.risk_label} · {t['source_' + prediction.source.value]}", rtl), unsafe_allow_html=True)
    st.caption(t["risk_label_note"])
    curvature_values = [0.0, 0.25, 0.5, 0.75, 1.0]
    speed_values = list(SPEED_LIMITS)
    left, right = st.columns(2)
    with left:
        st.caption(t["what_if_curvature"])
        st.markdown(ui.sweep_chart_svg([f"{v:.2f}" for v in curvature_values],
                                       sensitivity_curve(model, conditions, "curvature", curvature_values), None), unsafe_allow_html=True)
    with right:
        st.caption(t["what_if_speed"])
        st.markdown(ui.sweep_chart_svg([str(v) for v in speed_values], sensitivity_curve(model, conditions, "speed_limit", speed_values),
                                       speed_values.index(conditions.speed_limit) if conditions.speed_limit in speed_values else None), unsafe_allow_html=True)
    left, right = st.columns(2)
    for column, kind, values, current, caption in (
        (left, "lighting", LIGHTING_CONDITIONS, conditions.lighting, t["what_if_lighting"]),
        (right, "weather", WEATHER_CONDITIONS, conditions.weather, t["what_if_weather"]),
    ):
        with column:
            st.caption(caption)
            risks = sensitivity_curve(model, conditions, kind, list(values))
            names = option_labels(kind, lang)
            st.markdown(ui.probability_bars_html([(names(v), r) for v, r in zip(values, risks)], list(values).index(current), rtl), unsafe_allow_html=True)


def read_measurements(t) -> VehicleMeasurements:
    st.markdown(f'<div class="rg-note">{t["vehicle_hint"]}</div>', unsafe_allow_html=True)
    left, middle, right = st.columns(3)
    with left:
        speed = st.slider(t["speed_kmh"], 0, 160, 90, 5, key="m_speed")
        has_ahead = st.checkbox(t["has_vehicle_ahead"], value=True, key="m_has_ahead")
    with middle:
        gap = st.slider(t["gap_m"], 2, 100, 15, 1, key="m_gap", disabled=not has_ahead)
        offset = st.slider(t["lane_offset"], 0.0, 2.0, 0.2, 0.05, key="m_offset")
    with right:
        decel = st.slider(t["deceleration"], 0.0, 10.0, 0.5, 0.5, key="m_decel")
    return VehicleMeasurements(speed_kmh=float(speed), gap_to_vehicle_ahead_m=float(gap) if has_ahead else None,
                               lane_offset_m=float(offset), deceleration_mps2=float(decel))


def render_behavior_rules(detector: MeasurementBehaviorDetector, measurements: VehicleMeasurements, t, rtl: bool) -> None:
    section_title(t["rule_table_title"])
    names = t["behavior_names"]
    rows = []
    for label, confidence, metric, value in detector.evaluate_all(measurements):
        text = "—" if value != value else t["behavior_metric"][metric].format(v=value)  # value != value is True only for NaN
        state = t["rule_raised"] if confidence > 0 else t["rule_safe"]
        rows.append((f"{names[label]} · {text} · {state}", confidence))
    st.markdown(ui.probability_bars_html(rows, None, rtl), unsafe_allow_html=True)


def render_try_tab(application, t, lang: str, rtl: bool, settings, sound: bool) -> None:
    st.markdown(f'<div class="rg-note">{t["try_intro"]}</div>', unsafe_allow_html=True)

    section_title(t["pre_trip_header"])
    conditions = read_conditions(t, lang)
    if application.pre_trip_risk_model is not None:
        render_pre_trip_what_if(application.pre_trip_risk_model, conditions, t, lang, rtl)
    else:
        st.warning(application.status.pre_trip_risk)

    section_title(t["vehicle_header"])
    measurements = read_measurements(t)
    detector = MeasurementBehaviorDetector(settings.driving_behavior_rules)
    render_behavior_rules(detector, measurements, t, rtl)

    section_title(t["dashcam_header"])
    uploaded = st.file_uploader(t["upload_frame"], type=["jpg", "jpeg", "png"], key="try_image")
    image, real_probability = None, None
    if application.collision_classifier is None:
        st.info(t["dashcam_unavailable"])
    elif uploaded is not None:
        from PIL import Image

        image = Image.open(uploaded)
        st.image(image, width=360)
        real_probability = application.collision_classifier.collision_probability(image)
        st.markdown(ui.mini_gauge_bar_html(real_probability, t["collision_probability"], "", rtl), unsafe_allow_html=True)

    section_title(t["text_header"])
    description = st.text_area(t["text_header"], value=t["text_placeholder"], key="try_text", label_visibility="collapsed")
    if application.severity_estimator is None:
        st.info(t["text_unavailable"])
    elif st.button(t["analyze"], key="try_text_button"):
        analysis = application.severity_estimator.predict(description)
        items = [(f"{sev} · {t['impact_names'][sev]}", analysis.severity_probabilities[sev]) for sev in sorted(analysis.severity_probabilities)]
        st.markdown(ui.probability_bars_html(items, sorted(analysis.severity_probabilities).index(analysis.predicted_severity), rtl), unsafe_allow_html=True)

    section_title(t["fusion_header"])
    st.markdown(f'<div class="rg-note">{t["fusion_hint"]}</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        slider_probability = st.slider(t["simulated_collision"], 0.0, 1.0, 0.10, 0.01, key="custom_collision", disabled=real_probability is not None)
    with right:
        frames_count = st.slider(t["consecutive_frames"], 1, 6, 1, 1, key="custom_frames")
    st.caption(t["frames_hint"])

    probability = real_probability if real_probability is not None else slider_probability
    source = InputSource.TRAINED_MODEL if real_probability is not None else InputSource.SCENARIO_SCRIPT
    start = datetime.now().replace(microsecond=0)
    frames = [FrameInput(
        context=IncidentContext(road_name="Custom scenario", road_name_en="Custom scenario", timestamp=start + timedelta(seconds=2 * i), vehicle_id="TRY-001"),
        conditions=conditions, precomputed_dashcam=DashcamAnalysis(float(probability), source), measurements=measurements,
        incident_description=description if application.severity_estimator is not None else None, origin="live",
    ) for i in range(frames_count)]
    pipeline = application.new_pipeline(write_notification_files=False, record_incidents=False)
    results = pipeline.analyze_sequence(frames)
    render_decision_panel(results[-1], t, lang, rtl, settings, measurements, sound)
    if len(results) > 1:
        render_timeline(results, [2 * i for i in range(len(results))], len(results) - 1, t, settings)
    render_report_and_notification(results[-1], next((r.notification for r in results if r.notification), None), False, t, lang, rtl)


# =========================================================================== tab: video
def render_video_tab(application, t, lang: str, rtl: bool, settings, sound: bool) -> None:
    st.markdown(f'<div class="rg-note">{t["video_intro"]}</div>', unsafe_allow_html=True)
    try:
        import cv2  # noqa: F401
        opencv_ok = True
    except ImportError:
        opencv_ok = False
    if application.collision_classifier is None or not opencv_ok:
        st.info(t["video_unavailable"])
        return

    from road_guardian.video_analysis import analyze_video_frames, extract_frames

    uploaded = st.file_uploader(t["video_upload"], type=["mp4", "avi", "mov"], key="video_upload")
    every = st.slider(t["video_every"], 0.5, 5.0, 1.0, 0.5, key="video_every")
    st.caption(t["video_road_note"])
    if uploaded is None:
        return
    conditions = st.session_state.get("conditions") or RoadConditions()
    cache_key = (uploaded.name, uploaded.size, every, repr(conditions))
    if st.session_state.get("video_key") != cache_key:
        try:
            frames = extract_frames(uploaded.getvalue(), every, suffix=Path(uploaded.name).suffix or ".mp4")
        except ValueError as error:
            st.error(f"{t['video_error']}: {error}")
            return
        bar = st.progress(0.0)
        pipeline = application.new_pipeline(write_notification_files=False, record_incidents=True)
        results, seconds = analyze_video_frames(pipeline, frames, conditions, road_name=uploaded.name, vehicle_id="VIDEO-001",
                                                progress=lambda fraction: bar.progress(min(1.0, fraction)))
        st.session_state.update(video_key=cache_key, video_frames=frames, video_results=results, video_seconds=seconds)
    frames, results, seconds = st.session_state["video_frames"], st.session_state["video_results"], st.session_state["video_seconds"]

    peak = max(range(len(results)), key=lambda i: results[i].dashcam.collision_probability)
    st.caption(f"{len(frames)} {t['video_frames_analyzed']} · {t['video_peak']}: {results[peak].dashcam.collision_probability:.2f} ({seconds[peak]:.0f} {t['seconds']})")
    index = st.select_slider(t["video_moment"], options=list(range(len(results))), value=peak,
                             format_func=lambda i: f"{seconds[i]:.0f} {t['seconds']}", key="video_index")
    left, right = st.columns([1, 2])
    with left:
        st.image(frames[index].image, width=340)
    with right:
        render_timeline(results, [int(round(s)) for s in seconds], index, t, settings)
    render_decision_panel(results[index], t, lang, rtl, settings, None, sound)
    notification = next((r.notification for r in results[: index + 1] if r.notification is not None), None)
    render_report_and_notification(results[index], notification, any(r.decision.level == RiskLevel.CRASH for r in results), t, lang, rtl)


# =========================================================================== tab: incident log
def render_log_tab(application, t, lang: str, rtl: bool, settings) -> None:
    st.markdown(f'<div class="rg-note">{t["log_intro"]}</div>', unsafe_allow_html=True)
    log = application.incident_log
    if log is None:
        st.warning("Incident log is disabled (the database file could not be created).")
        return
    summary = log.summary()
    columns = st.columns(4)
    for column, label, value in zip(columns, (t["log_total"], t["log_confirmed"], t["log_false"], t["log_unreviewed"]),
                                    (summary["total"], summary["confirmed"], summary["false_alarms"], summary["unreviewed"])):
        with column:
            st.metric(label, value)
    events = log.recent(200)
    if not events:
        st.info(t["log_empty"])
        return

    level_names = settings.user_interface.risk_level_labels[lang]
    table = pd.DataFrame([{
        t["log_cols"]["id"]: e["id"], t["log_cols"]["event_time"]: e["event_time"].replace("T", " "), t["log_cols"]["vehicle_id"]: e["vehicle_id"],
        t["log_cols"]["road_name"]: e["road_name"], t["log_cols"]["level"]: level_names[e["level"]], t["log_cols"]["risk_score"]: e["risk_score"],
        t["log_cols"]["origin"]: t["log_origin"].get(e["origin"], e["origin"]), t["log_cols"]["feedback"]: t["log_feedback_names"].get(e["feedback"], "—"),
    } for e in events])
    st.dataframe(table, hide_index=True)

    chosen = st.selectbox(t["log_select"], [e["id"] for e in events], key="log_event",
                          format_func=lambda i: next(f"#{e['id']} · {level_names[e['level']]} · {e['event_time'].replace('T', ' ')}" for e in events if e["id"] == i))
    first, second, third = st.columns(3)
    new_feedback, pressed = None, False
    with first:
        if st.button(t["log_mark_false"], key="log_false"):
            new_feedback, pressed = "false_alarm", True
    with second:
        if st.button(t["log_mark_confirmed"], key="log_confirm"):
            new_feedback, pressed = "confirmed", True
    with third:
        if st.button(t["log_clear"], key="log_clear"):
            new_feedback, pressed = None, True
    if pressed:
        log.set_feedback(int(chosen), new_feedback)
        rerun = getattr(st, "rerun", None) or getattr(st, "experimental_rerun")
        rerun()


# =========================================================================== tabs: architecture and results
def render_architecture_tab(t, lang: str, rtl: bool, settings) -> None:
    section_title(t["arch_title"])
    st.graphviz_chart(ui.architecture_dot(lang))
    section_title(t["arch_fusion_title"])
    st.markdown(t["arch_fusion_text"])
    st.latex(r"\mathrm{score} = 100 \times \Bigl(1 - \prod_i \,(1 - c_i)\Bigr)")
    fusion, rules = settings.fusion, settings.driving_behavior_rules
    rows = [
        ("road_context_weight", fusion.road_context_weight), ("collision_vision_weight", fusion.collision_vision_weight),
        ("collision_vision_noise_floor", fusion.collision_vision_noise_floor), ("reported_incident_text_weight", fusion.reported_incident_text_weight),
        *[(f"behavior_weight · {name}", weight) for name, weight in fusion.driving_behavior_weights.items() if name != "none"],
        ("warning_threshold / danger_threshold", f"{fusion.warning_threshold:.0f} / {fusion.danger_threshold:.0f}"),
        ("crash: probability_threshold", fusion.crash_confirmation.probability_threshold),
        ("crash: frames_required / window_size", f"{fusion.crash_confirmation.frames_required} / {fusion.crash_confirmation.window_size}"),
        ("crash: single_frame_threshold", "off" if fusion.crash_confirmation.single_frame_threshold is None else fusion.crash_confirmation.single_frame_threshold),
        ("tailgating: headway safe / critical (s)", f"{rules.tailgating_headway_safe_s} / {rules.tailgating_headway_critical_s}"),
        ("lane departure: offset safe / critical (m)", f"{rules.lane_offset_safe_m} / {rules.lane_offset_critical_m}"),
        ("harsh braking: safe / critical (m/s²)", f"{rules.harsh_braking_safe_mps2} / {rules.harsh_braking_critical_mps2}"),
    ]
    st.caption(t["arch_weights"])
    st.markdown("| parameter | value |\n|---|---|\n" + "\n".join(f"| `{k}` | {v} |" for k, v in rows))
    st.warning(t["arch_honesty"])


def render_results_tab(t, lang: str, rtl: bool) -> None:
    section_title(t["results_title"])
    metrics_path = PROJECT_ROOT / "reports" / "model_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    names = {"pre_trip_risk": t["module_pre_trip"], "incident_text_severity": t["module_text"], "dashcam_collision": t["module_dashcam"]}
    for key, title in names.items():
        entry = metrics.get(key, {})
        status = entry.get("status", "pending")
        rows = [(t["metric_model"], entry.get("model", {}).get(lang, "—")), (t["metric_data"], entry.get("data", {}).get(lang, "—")),
                (t["metric_note"], entry.get("note", {}).get(lang, "—"))]
        st.markdown(ui.result_card_html(title, status, t["status_" + status], rows, rtl), unsafe_allow_html=True)
        values = entry.get("metrics") or {}
        if values:
            for column, (name, value) in zip(st.columns(len(values)), values.items()):
                with column:
                    st.metric(name, f"{value:.3f}")
    section_title(t["limits_title"])
    direction = "rtl" if rtl else "ltr"
    for limitation in t["limitations"]:
        st.markdown(f'<div class="rg-limit" dir="{direction}">{ui.inline_markdown(limitation)}</div>', unsafe_allow_html=True)


# =========================================================================== page
def main() -> None:
    st.set_page_config(page_title="Road Guardian", page_icon="🛡️", layout="wide")
    stylesheet = "\n".join(line for line in (PROJECT_ROOT / "app" / "styles.css").read_text(encoding="utf-8").splitlines() if line.strip())
    st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)

    application = get_application()
    settings = application.settings

    with st.sidebar:
        lang = st.radio("اللغة / Language", ["ar", "en"], index=0 if settings.user_interface.default_language == "ar" else 1,
                        format_func=lambda code: "العربية" if code == "ar" else "English", horizontal=True, key="language")
        t = TEXT[lang]
        rtl = lang == "ar"
        present = st.checkbox(t["presentation_mode"], value=False, key="presentation_mode")
        sound = st.checkbox(t["sound_alerts"], value=False, key="sound_alerts")
        st.markdown(f'<div class="rg-section">{t["sidebar_modules"]}</div>', unsafe_allow_html=True)
        status = application.status
        for name, loaded, message in (
            (t["module_pre_trip"], status.pre_trip_risk_loaded, status.pre_trip_risk),
            (t["module_dashcam"], status.dashcam_collision_loaded, status.dashcam_collision),
            (t["module_text"], status.incident_text_loaded, status.incident_text),
        ):
            st.markdown(ui.status_pill_html(name, loaded, message, t["loaded"], t["not_loaded"]), unsafe_allow_html=True)
        st.caption(t["sidebar_note"])
    if present:
        st.markdown(f"<style>{ui.presentation_css()}</style>", unsafe_allow_html=True)

    st.markdown(ui.hero_html(t["app_title"], t["tagline"], rtl), unsafe_allow_html=True)
    tabs = st.tabs([t["tab_scenarios"], t["tab_try"], t["tab_video"], t["tab_log"], t["tab_architecture"], t["tab_results"]])
    with tabs[0]:
        render_scenarios_tab(application, t, lang, rtl, settings, sound)
    with tabs[1]:
        render_try_tab(application, t, lang, rtl, settings, sound)
    with tabs[2]:
        render_video_tab(application, t, lang, rtl, settings, sound)
    with tabs[3]:
        render_log_tab(application, t, lang, rtl, settings)
    with tabs[4]:
        render_architecture_tab(t, lang, rtl, settings)
    with tabs[5]:
        render_results_tab(t, lang, rtl)
    st.markdown(f'<div class="rg-footer">{t["footer"]}</div>', unsafe_allow_html=True)


main()
