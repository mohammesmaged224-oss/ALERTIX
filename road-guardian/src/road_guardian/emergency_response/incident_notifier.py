"""Emergency / insurance notification. Delivery is SIMULATED.

Channels:
  * SimulatedEmailChannel : writes the e-mail and its JSON payload to an outbox folder.
  * InMemoryEmailChannel  : nothing is written (used by the interactive "try it" screens so they never fill the disk).
To go live, implement `NotificationChannel.deliver` for a real service (SMTP, webhook, an official emergency API)
and pass it to IncidentNotifier. Nothing else in the project has to change.

A delivery failure never breaks the pipeline: the notification is returned with status FAILED (<reason>)
and is retried on the next frame (the cooldown starts only after a successful delivery).
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Mapping, Optional, Protocol

from ..data_contracts import EmergencyNotification, FusionDecision, IncidentContext, IncidentReport


class NotificationChannel(Protocol):
    name: str

    def deliver(self, notification: EmergencyNotification) -> EmergencyNotification: ...


class SimulatedEmailChannel:
    """Writes the e-mail and its machine-readable payload to disk instead of sending anything."""

    name = "simulated_email"

    def __init__(self, outbox_directory: Path) -> None:
        self._outbox = Path(outbox_directory)

    def deliver(self, notification: EmergencyNotification) -> EmergencyNotification:
        self._outbox.mkdir(parents=True, exist_ok=True)
        stamp = notification.created_at.strftime("%Y%m%d_%H%M%S")
        vehicle = str(notification.payload.get("vehicle_id", "vehicle"))
        base = self._outbox / f"incident_{vehicle}_{stamp}"
        base.with_suffix(".json").write_text(json.dumps(notification.payload, ensure_ascii=False, indent=2), encoding="utf-8")
        email_text = f"To: {', '.join(notification.recipients)}\nSubject: {notification.subject}\n\n{notification.body}\n"
        base.with_suffix(".txt").write_text(email_text, encoding="utf-8")
        return replace(notification, status="SIMULATED_SENT", stored_at=str(base.with_suffix(".txt")))


class InMemoryEmailChannel:
    """Pretends to send the e-mail without touching the disk."""

    name = "simulated_email_in_memory"

    def deliver(self, notification: EmergencyNotification) -> EmergencyNotification:
        return replace(notification, status="SIMULATED_SENT")


class IncidentNotifier:
    def __init__(self, channel: NotificationChannel, recipients: Mapping[str, str], cooldown_seconds: int) -> None:
        self._channel = channel
        self._recipients = tuple(recipients.values())
        self._cooldown = timedelta(seconds=cooldown_seconds)
        self._last_sent_by_vehicle: Dict[str, datetime] = {}

    def reset(self) -> None:
        self._last_sent_by_vehicle.clear()

    def notify(self, decision: FusionDecision, report: IncidentReport, context: IncidentContext) -> Optional[EmergencyNotification]:
        """Returns the notification, or None while the cooldown of the same vehicle is active."""
        event_time = context.timestamp
        last = self._last_sent_by_vehicle.get(context.vehicle_id)
        if last is not None and abs(event_time - last) < self._cooldown:
            return None

        payload = {
            "incident_type": report.fields.get("incident_type"),
            "severity": report.fields.get("severity"),
            "risk_score": decision.risk_score,
            "crash_confirmed": decision.crash_confirmed,
            "confirmation": decision.crash_confirmation_detail,
            "road": context.road_name,
            "vehicle_id": context.vehicle_id,
            "timestamp": event_time.isoformat(),
            "coordinates": report.fields.get("coordinates"),
            "report_ar": report.text_ar,
            "report_en": report.text_en,
            "note": "SIMULATION: in production this payload is sent to an official emergency/insurance API.",
        }
        body = (f"{report.text_ar}\n\n{report.text_en}\n\n"
                "[محاكاة] في التطبيق الفعلي تُرسل هذه البيانات إلى واجهة برمجة رسمية لجهة الطوارئ أو التأمين.\n\n"
                "[Simulation] In production this is sent to an official emergency or insurance API.")
        notification = EmergencyNotification(
            channel=self._channel.name, recipients=self._recipients,
            subject=f"[Road Guardian] {report.fields.get('incident_type', 'incident').capitalize()} detected - {context.road_name_en or context.road_name} - {event_time:%H:%M}",
            body=body, payload=payload, status="PENDING", created_at=event_time,
        )
        try:
            delivered = self._channel.deliver(notification)
        except Exception as error:  # noqa: BLE001 - a failing channel must not stop the safety pipeline
            return replace(notification, status=f"FAILED ({type(error).__name__}: {error})")
        self._last_sent_by_vehicle[context.vehicle_id] = event_time
        return delivered
