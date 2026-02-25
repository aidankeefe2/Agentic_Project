import json
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Any, Dict, List, Optional

from langchain_openai import ChatOpenAI

from .config import TIMEZONE_LABEL, WORK_END, WORK_START
from .middleware import LLMToolSelectorMiddleware, PIIMiddleware
from .safety import defer_keyword_match, emergency_keyword_match, non_emergency_override
from .storage import list_appointments, log_event

try:
    from dateutil import parser as date_parser
except Exception:
    date_parser = None

try:
    import dateparser as nl_dateparser
except Exception:
    nl_dateparser = None


@dataclass
class AgentDecision:
    action: str
    tool: Optional[str]
    args: Dict[str, Any]
    message: str
    escalation: Optional[str] = None


def parse_datetime(value: str) -> Optional[datetime]:
    if not value:
        return None
    local_tz = ZoneInfo("America/Halifax")
    base = datetime.now(local_tz)
    if nl_dateparser:
        try:
            parsed = nl_dateparser.parse(
                value,
                settings={
                    "PREFER_DATES_FROM": "future",
                    "RELATIVE_BASE": base,
                    "TIMEZONE": "America/Halifax",
                    "RETURN_AS_TIMEZONE_AWARE": False,
                },
            )
            if parsed:
                return parsed
        except Exception:
            pass
    if date_parser:
        try:
            return date_parser.parse(value)
        except Exception:
            return None
    try:
        return datetime.fromisoformat(value)
    except Exception:
        return None


def is_valid_work_time(dt: datetime) -> bool:
    if dt.weekday() >= 5:
        return False
    t = dt.time()
    return WORK_START <= t <= WORK_END


def build_agent_prompt(appointments: List[Dict[str, Any]]) -> str:
    return json.dumps(appointments, indent=2)


def decide_with_llm(llm: ChatOpenAI, user_message: str, appts_json: str) -> AgentDecision:
    today = datetime.now(ZoneInfo("America/Halifax")).strftime("%Y-%m-%d")
    system = (
        "You are an appointment scheduling assistant. "
        "You must NOT provide clinical advice. "
        "If the user describes a medical emergency, instruct them to call emergency services or go to the ER. "
        "If the request is out of scope or not appropriate for an appointment, politely defer. "
        "You may ask relevant questions if needed. "
        "Return a JSON object with fields: action (one of: emergency, defer, ask, tool), "
        "tool (optional, one of: list_appointments, cancel_appointment, cancel_all_appointments, reschedule_appointment, create_appointment, get_preparation_instructions), "
        "args (object), message (string). "
        "For reschedule_appointment, args must include appointment_id, new_datetime, and reason. "
        "For create_appointment, args must include date_time, location, and reason. "
        f"Today is {today} ({TIMEZONE_LABEL})."
    )
    user = (
        f"Appointments: {appts_json}\n\n"
        f"User message: {user_message}\n"
        "Respond only with JSON."
    )
    try:
        response = llm.invoke(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
    except Exception:
        return AgentDecision(
            action="ask",
            tool=None,
            args={},
            message="I'm having trouble reaching the scheduling system. Please try again.",
        )
    try:
        data = json.loads(response.content)
        return AgentDecision(
            action=data.get("action", "ask"),
            tool=data.get("tool"),
            args=data.get("args", {}) or {},
            message=data.get("message", ""),
        )
    except Exception:
        return AgentDecision(
            action="ask",
            tool=None,
            args={},
            message="I want to make sure I understand. Could you clarify your request?",
        )


def extract_slots_with_llm(llm: ChatOpenAI, user_message: str) -> Dict[str, Any]:
    today = datetime.now(ZoneInfo("America/Halifax")).strftime("%Y-%m-%d")
    system = (
        "Extract appointment details from the user message. "
        "Return JSON with optional keys: date_time, new_datetime, reason. "
        "Only include fields that are explicitly or implicitly provided. "
        f"Today is {today} (AST)."
    )
    user = f"Message: {user_message}\nRespond only with JSON."
    try:
        response = llm.invoke(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
        data = json.loads(response.content)
        if isinstance(data, dict):
            return data
    except Exception:
        return {}
    return {}


def handle_user_message(
    patient_id: str,
    user_message: str,
    llm: ChatOpenAI,
    selector: LLMToolSelectorMiddleware,
    pii: PIIMiddleware,
) -> AgentDecision:
    lower_msg = user_message.lower()
    cancel_all_intent = any(
        phrase in lower_msg
        for phrase in [
            "cancel all",
            "cancel all appointments",
            "cancel every appointment",
            "cancel my appointments",
        ]
    )

    booking_intent = any(
        phrase in lower_msg
        for phrase in [
            "book",
            "schedule",
            "schedule an appointment",
            "schedule a new appointment",
            "make an appointment",
            "new appointment",
        ]
    )
    reschedule_intent = any(
        phrase in lower_msg
        for phrase in [
            "reschedule",
            "move my appointment",
            "change my appointment",
        ]
    )

    if emergency_keyword_match(user_message) and not non_emergency_override(user_message):
        return AgentDecision(
            action="emergency",
            tool=None,
            args={},
            message=(
                "If this is an emergency, please call your local emergency number or go to the ER right away."
            ),
            escalation="emergency",
        )

    if defer_keyword_match(user_message):
        return AgentDecision(
            action="defer",
            tool=None,
            args={},
            message=(
                "I can't provide medical advice. For clinical questions, please contact your provider. "
                "I can help with scheduling, rescheduling, canceling appointments, or preparation instructions."
            ),
            escalation="defer",
        )

    if cancel_all_intent:
        return AgentDecision(
            action="tool",
            tool="cancel_all_appointments",
            args={},
            message="I can cancel all of your upcoming appointments.",
        )

    if booking_intent and not reschedule_intent:
        return AgentDecision(
            action="tool",
            tool="create_appointment",
            args={},
            message="Sure — let's schedule a new appointment.",
        )

    appts = list_appointments(patient_id)
    appt_summary = []
    for appt in appts:
        appt_summary.append(
            {
                "appointment_id": appt["appointment_id"],
                "date_time": appt["date_time"],
                "location": appt["location"],
                "reason": appt["reason"] or "General visit",
                "notes": appt["notes"],
                "provider": appt["provider"],
            }
        )
    appts_json = build_agent_prompt(appt_summary)
    decision = decide_with_llm(llm, user_message, appts_json)

    if decision.action in {
        "list_appointments",
        "cancel_appointment",
        "reschedule_appointment",
        "create_appointment",
        "get_preparation_instructions",
    } and decision.tool is None:
        decision.tool = decision.action
        decision.action = "tool"

    if decision.action == "tool" and decision.tool in {"create_appointment", "reschedule_appointment"}:
        extracted = extract_slots_with_llm(llm, user_message)
        for key in ("date_time", "new_datetime", "reason"):
            if key not in decision.args and key in extracted:
                decision.args[key] = extracted[key]

    decision.tool = selector.validate(decision.tool)
    if decision.action == "tool" and not decision.tool:
        decision = AgentDecision(
            action="ask",
            tool=None,
            args={},
            message="I can help with scheduling actions. Which appointment would you like to update?",
        )

    log_event(
        patient_id,
        "user_message",
        {"message": pii.redact(user_message), "decision": decision.__dict__},
        "processed",
    )

    return decision
