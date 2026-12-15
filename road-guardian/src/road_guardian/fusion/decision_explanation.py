"""Human-readable explanation of a fusion decision (Arabic or English)."""

from __future__ import annotations

from typing import List

from ..data_contracts import FusionDecision
from ..modules.incident_text.incident_report_writer import SOURCE_LABEL_AR, SOURCE_LABEL_EN


def explain_decision(decision: FusionDecision, language: str = "ar") -> List[str]:
    arabic = language == "ar"
    labels = SOURCE_LABEL_AR if arabic else SOURCE_LABEL_EN
    lines: List[str] = []

    ranked = sorted((c for c in decision.contributions if c.available and c.score_points >= 0.5),
                    key=lambda c: c.score_points, reverse=True)
    for contribution in ranked:
        name = labels.get(contribution.source_key, contribution.source_key)
        lines.append(f"{name}: أضاف حوالي {contribution.score_points:.0f} نقطة للمؤشر" if arabic
                     else f"{name}: added about {contribution.score_points:.0f} points to the score")

    if decision.crash_override_points >= 0.5:
        lines.append(f"قاعدة تأكيد التصادم: رفعت المؤشر {decision.crash_override_points:.0f} نقطة إضافية (حد أدنى للتصادم المؤكَّد)" if arabic
                     else f"Crash-confirmation rule: added {decision.crash_override_points:.0f} more points (minimum score for a confirmed crash)")

    rule, votes, window, newest = (decision.crash_confirmation_rule, decision.crash_confirmation_votes,
                                   decision.crash_confirmation_window, decision.crash_confirmation_newest)
    if decision.crash_confirmed and rule == "single_frame":
        lines.append(f"تم تأكيد التصادم: الإطار الأحدث ({newest:.2f}) تجاوز حد التأكيد المباشر" if arabic
                     else f"Crash confirmed: the newest frame ({newest:.2f}) exceeded the immediate-confirmation threshold")
    elif decision.crash_confirmed:
        lines.append(f"تم تأكيد التصادم: {votes} من آخر {window} إطارات فوق حد الاحتمال" if arabic
                     else f"Crash confirmed: {votes} of the last {window} frames are above the probability threshold")
    elif decision.crash_suspected:
        lines.append(f"اشتباه تصادم: {votes} من آخر {window} إطارات فوق الحد، بانتظار إطار تأكيد آخر" if arabic
                     else f"Crash suspected: {votes} of the last {window} frames above threshold, waiting for another confirming frame")

    if decision.missing_sources:
        names = ("، " if arabic else ", ").join(labels.get(k, k) for k in decision.missing_sources)
        lines.append(("مصادر غير متاحة في هذا القرار: " if arabic else "Sources not available for this decision: ") + names)
    return lines
