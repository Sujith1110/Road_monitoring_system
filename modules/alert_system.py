"""
Alert System Module
────────────────────────────────────────────────────────────────────
Responsibilities:
  • Convert driver/road results into structured Alert objects
  • Deduplicate / throttle repeated alerts
  • Emit socket events for audio/visual dashboard alerts
  • Escalate un-responded CRITICAL alerts to emergency SMS (Twilio)
"""

import time
import threading
from dataclasses import dataclass, field
from typing import List, Optional

from config import Config


# ─────────────────────────────────────────────
# Alert definition
# ─────────────────────────────────────────────

@dataclass
class Alert:
    id: str
    type: str
    severity: str
    message: str
    ts: float = field(default_factory=time.time)
    responded: bool = False


# ─────────────────────────────────────────────
# Driver event rules
# ─────────────────────────────────────────────
# IMPORTANT: the first item in each tuple ("key") MUST match a real key
# that DriverMonitor.process() actually puts in its results dict.
# DriverMonitor currently outputs these boolean keys:
#   drowsy, sleeping, yawning, phone_usage, distracted
#
# FIXED BUGS from the previous version:
#   • "yawn_detected" did not exist anywhere → changed to "yawning"
#     (yawn alerts could never fire before this fix)
#   • "drowsy" and "sleeping" were never checked at all (the old code
#     tried to read a "state" field that DriverMonitor never sets)
#     → added explicit rules for them here

DRIVER_EVENT_RULES = [
    (
        "sleeping",
        True,
        "SLEEPING",
        "CRITICAL",
        "🚨 Driver appears to be sleeping! Immediate action required.",
    ),
    (
        "drowsy",
        True,
        "DROWSINESS",
        "HIGH",
        "⚠ Drowsiness detected. Take a break immediately.",
    ),
    (
        "yawning",
        True,
        "YAWNING",
        "MEDIUM",
        "⚠ Yawning detected. Driver may be fatigued.",
    ),
    (
        "phone_usage",
        True,
        "PHONE_USAGE",
        "HIGH",
        "⚠ Mobile phone usage detected while driving!",
    ),
    (
        "distracted",
        True,
        "DISTRACTION",
        "HIGH",
        "⚠ Driver distraction detected.",
    ),
]


# ─────────────────────────────────────────────
# Road alert rules
# ─────────────────────────────────────────────
# These already matched road_monitor.py's real output keys, kept as-is.

ROAD_RULES = [
    (
        "lane_deviation",
        True,
        "LANE_DEVIATION",
        "HIGH",
        "⚠ Lane deviation detected!",
    ),
    (
        "over_speed",
        True,
        "OVER_SPEED",
        "HIGH",
        "⚠ Vehicle exceeding safe speed limit!",
    ),
]

# FCW severity → alert severity mapping. road_monitor.py's fcw dict
# looks like: {"warning": bool, "level": "WARNING"/"DANGER"/"EMERGENCY", ...}
FCW_SEVERITY_MAP = {
    "WARNING":   "MEDIUM",
    "DANGER":    "HIGH",
    "EMERGENCY": "CRITICAL",
}


class AlertSystem:
    """Manages alert evaluation, deduplication, and escalation."""

    COOLDOWN = {
        "CRITICAL": 5,
        "HIGH": 8,
        "MEDIUM": 15,
        "LOW": 30,
    }

    def __init__(self, socketio=None):
        self.cfg = Config()
        self.socketio = socketio

        self._last_fired: dict = {}
        self._escalations: dict = {}
        self._active_alerts: dict = {}

    # ─────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────

    def evaluate(
        self,
        driver_results: dict,
        road_results: dict,
    ) -> List[dict]:
        """
        Evaluate current monitoring results against alert rules.
        Returns a list of new alerts emitted during this evaluation.
        """

        now = time.time()
        alerts = []

        # ─────────────────────────────────────────
        # Skip fake/placeholder frames entirely.
        # app.py sets 'camera_unavailable': True when a camera never
        # opened and it's feeding a placeholder image instead of real
        # video. Running detection AI on that placeholder can produce
        # meaningless "detections" (e.g. lane lines from on-screen
        # text) that would otherwise get logged as if they were real.
        # ─────────────────────────────────────────
        driver_ok = not driver_results.get("camera_unavailable", False)
        road_ok   = not road_results.get("camera_unavailable", False)

        # ─────────────────────────────────────────
        # Evaluate driver events
        # ─────────────────────────────────────────
        if driver_ok:
            for (key, val, atype, severity, msg) in DRIVER_EVENT_RULES:
                if driver_results.get(key) == val:
                    if self._should_fire(atype, severity, now):
                        alert = self._fire(atype, severity, msg)
                        alerts.append(self._to_dict(alert))

        # ─────────────────────────────────────────
        # Evaluate road events
        # ─────────────────────────────────────────
        if road_ok:
            for (key, val, atype, severity, msg) in ROAD_RULES:
                if road_results.get(key) == val:
                    if self._should_fire(atype, severity, now):
                        alert = self._fire(atype, severity, msg)
                        alerts.append(self._to_dict(alert))

            # ── Pedestrian proximity alert ──────────────
            pedestrians = road_results.get("pedestrians_detected")
            if pedestrians:
                n = len(pedestrians)
                atype = "PEDESTRIAN_DETECTED"
                severity = "HIGH"
                if self._should_fire(atype, severity, now):
                    msg = f"⚠ {n} pedestrian(s) detected nearby!"
                    alert = self._fire(atype, severity, msg)
                    alerts.append(self._to_dict(alert))

            # ── Forward Collision Warning alert ─────────
            fcw = road_results.get("fcw")
            if fcw and fcw.get("warning"):
                level = fcw.get("level", "WARNING")
                severity = FCW_SEVERITY_MAP.get(level, "HIGH")
                atype = "COLLISION_WARNING"
                if self._should_fire(atype, severity, now):
                    msg = fcw.get("message", "⚠ Forward collision risk detected!")
                    alert = self._fire(atype, severity, msg)
                    alerts.append(self._to_dict(alert))

        return alerts

    def mark_responded(self, alert_id: Optional[str]):
        """Mark an alert as acknowledged and cancel any pending escalation."""
        if not alert_id:
            return

        alert = self._active_alerts.get(alert_id)
        if alert:
            alert.responded = True

        timer = self._escalations.pop(alert_id, None)
        if timer:
            timer.cancel()

        self._active_alerts.pop(alert_id, None)

    # ─────────────────────────────────────────────
    # Internal
    # ─────────────────────────────────────────────

    def _should_fire(self, atype: str, severity: str, now: float) -> bool:
        cooldown = self.COOLDOWN.get(severity, 10)
        last = self._last_fired.get(atype, 0)
        return (now - last) >= cooldown

    def _fire(self, atype: str, severity: str, msg: str) -> Alert:
        alert_id = f"{atype}_{int(time.time() * 1000)}"

        alert = Alert(id=alert_id, type=atype, severity=severity, message=msg)

        self._last_fired[atype] = time.time()
        self._active_alerts[alert_id] = alert

        if self.socketio:
            self.socketio.emit("alert", self._to_dict(alert))

        if severity in ("HIGH", "CRITICAL"):
            timer = threading.Timer(
                self.cfg.ALERT_ESCALATION_SECONDS,
                self._escalate,
                args=(alert,),
            )
            timer.daemon = True
            timer.start()
            self._escalations[alert_id] = timer

        return alert

    def _escalate(self, alert: Alert):
        """Send emergency SMS if the alert was not acknowledged."""
        if alert.responded:
            return

        print(f"[AlertSystem] Escalating alert: {alert.type} — {alert.message}")

        if self.socketio:
            self.socketio.emit(
                "emergency_escalation",
                {"alert_id": alert.id, "message": alert.message, "type": alert.type},
            )

        if self.cfg.TWILIO_SID and self.cfg.TWILIO_TOKEN:
            self._send_sms(alert)
        else:
            print("[AlertSystem] Twilio not configured — SMS skipped")

        self._escalations.pop(alert.id, None)
        self._active_alerts.pop(alert.id, None)

    def _send_sms(self, alert: Alert):
        db = None
        try:
            from twilio.rest import Client
            from database.db import get_db, EmergencyContact

            db = get_db()
            contacts = db.query(EmergencyContact).limit(5).all()
            client = Client(self.cfg.TWILIO_SID, self.cfg.TWILIO_TOKEN)

            for contact in contacts:
                body = (
                    "🚨 DRIVER ALERT\n"
                    f"Type: {alert.type}\n"
                    f"{alert.message}\n"
                    "Driver may need assistance. Please check."
                )
                client.messages.create(
                    body=body,
                    from_=self.cfg.TWILIO_FROM,
                    to=contact.phone,
                )
                print(f"[AlertSystem] SMS sent to {contact.name} ({contact.phone})")

        except Exception as exc:
            print(f"[AlertSystem] SMS error: {exc}")

        finally:
            if db is not None:
                db.close()

    @staticmethod
    def _to_dict(alert: Alert) -> dict:
        return {
            "alert_id": alert.id,
            "type": alert.type,
            "severity": alert.severity,
            "message": alert.message,
            "ts": alert.ts,
        }