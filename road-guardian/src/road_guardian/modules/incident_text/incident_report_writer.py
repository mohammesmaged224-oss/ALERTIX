"""Builds the automatic incident report (Arabic and English) from structured pipeline outputs.

The report is template-based on purpose: every sentence is traceable to a measured value,
nothing is "generated" freely. The traffic-impact line is added only when the text model ran.
"""

from __future__ import annotations

from typing import Dict, Optional

from ...data_contracts import (
    DashcamAnalysis, FusionDecision, IncidentContext, IncidentReport, IncidentTextAnalysis,
    RiskLevel, RoadConditions,
)

WEATHER_AR = {"clear": "طقس صافٍ", "rainy": "طقس ممطر", "foggy": "طقس ضبابي"}
WEATHER_EN = {"clear": "clear weather", "rainy": "rainy weather", "foggy": "foggy weather"}
LIGHTING_AR = {"daylight": "إضاءة نهارية", "dim": "إضاءة خافتة", "night": "ليلًا"}
LIGHTING_EN = {"daylight": "daylight", "dim": "dim light", "night": "night"}
SEVERITY_LABEL_AR = {RiskLevel.CRASH: "عالي", RiskLevel.DANGER: "عالي", RiskLevel.WARNING: "متوسط", RiskLevel.NORMAL: "منخفض"}
SEVERITY_LABEL_EN = {RiskLevel.CRASH: "High", RiskLevel.DANGER: "High", RiskLevel.WARNING: "Medium", RiskLevel.NORMAL: "Low"}
TRAFFIC_IMPACT_AR = {1: "تأثير مروري ضئيل", 2: "تأثير مروري محدود", 3: "إغلاق جزئي للمسارات", 4: "إغلاق شديد أو طريق مغلق"}
TRAFFIC_IMPACT_EN = {1: "minimal traffic impact", 2: "limited traffic impact", 3: "partial lane closure", 4: "severe impact or road closed"}
SOURCE_LABEL_AR = {
    "road_context": "ظروف الطريق", "collision_vision": "تحليل الداشكام", "driving_behavior": "سلوك القيادة",
    "reported_incident_text": "وصف الحادث النصي",
}
SOURCE_LABEL_EN = {
    "road_context": "road conditions", "collision_vision": "dashcam analysis", "driving_behavior": "driving behavior",
    "reported_incident_text": "incident text",
}


class IncidentReportWriter:
    def write(
        self,
        decision: FusionDecision,
        context: IncidentContext,
        conditions: Optional[RoadConditions] = None,
        dashcam: Optional[DashcamAnalysis] = None,
        incident_text: Optional[IncidentTextAnalysis] = None,
    ) -> IncidentReport:
        clock = context.timestamp.strftime("%H:%M")
        date = context.timestamp.strftime("%Y-%m-%d")
        score = round(decision.risk_score)
        weather_ar = WEATHER_AR.get(conditions.weather, "") if conditions else ""
        weather_en = WEATHER_EN.get(conditions.weather, "") if conditions else ""
        incident_ar = "تصادم" if decision.crash_confirmed else "حالة خطر"
        incident_en = "collision" if decision.crash_confirmed else "hazardous situation"

        where_when_ar = f"على {context.road_name} الساعة {clock}" + (f" في {weather_ar}" if weather_ar else "")
        where_when_en = f"on {context.road_name_en or context.road_name} at {clock}" + (f" in {weather_en}" if weather_en else "")
        main_ar = (f"تم رصد {incident_ar} {where_when_ar}، مستوى الخطورة: "
                   f"{SEVERITY_LABEL_AR[decision.level]} (Risk Score = {score}).")
        main_en = (f"A {incident_en} was detected {where_when_en}. Severity: "
                   f"{SEVERITY_LABEL_EN[decision.level]} (Risk Score = {score}).")

        details_ar, details_en = [], []
        if dashcam is not None:
            percent = round(dashcam.collision_probability * 100)
            details_ar.append(f"احتمال التصادم من الداشكام: {percent}%")
            details_en.append(f"Dashcam collision probability: {percent}%")
        top = decision.top_contribution
        if top is not None:
            details_ar.append(f"أكبر عامل مؤثر: {SOURCE_LABEL_AR.get(top.source_key, top.source_key)}")
            details_en.append(f"Main contributing factor: {SOURCE_LABEL_EN.get(top.source_key, top.source_key)}")
        if incident_text is not None:
            details_ar.append(f"التأثير المروري المتوقع: {TRAFFIC_IMPACT_AR[incident_text.predicted_severity]}")
            details_en.append(f"Expected traffic impact: {TRAFFIC_IMPACT_EN[incident_text.predicted_severity]}")
        if decision.crash_confirmation_detail:
            details_en.append(f"Confirmation: {decision.crash_confirmation_detail}")

        text_ar = main_ar + (" " + " · ".join(details_ar) + "." if details_ar else "")
        text_en = main_en + (" " + " · ".join(details_en) + "." if details_en else "")

        fields: Dict[str, str] = {
            "incident_type": "collision" if decision.crash_confirmed else "hazard",
            "road": context.road_name,
            "date": date,
            "time": clock,
            "vehicle_id": context.vehicle_id,
            "risk_score": str(score),
            "severity": SEVERITY_LABEL_EN[decision.level],
        }
        if conditions is not None:
            fields["weather"] = conditions.weather
            fields["lighting"] = conditions.lighting
        if context.latitude is not None and context.longitude is not None:
            fields["coordinates"] = f"{context.latitude:.5f},{context.longitude:.5f}"
        if dashcam is not None:
            fields["collision_probability"] = f"{dashcam.collision_probability:.2f}"
        return IncidentReport(text_ar=text_ar, text_en=text_en, fields=fields)
