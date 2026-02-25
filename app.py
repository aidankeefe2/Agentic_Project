import html
import os
import re
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from agents.nodes import (
    LLMToolEmulatorMiddleware,
    LLMToolSelectorMiddleware,
    PIIMiddleware,
    TIMEZONE_LABEL,
    cancel_appointment,
    cancel_all_appointments,
    create_appointment,
    defer_keyword_match,
    emergency_keyword_match,
    non_emergency_override,
    extract_slots_with_llm,
    get_appointment,
    get_patient,
    get_patient_by_id,
    get_patients_by_last_name_dob,
    get_preparation_instructions,
    handle_user_message,
    init_db,
    is_valid_work_time,
    list_appointments,
    log_event,
    parse_datetime,
    reschedule_appointment,
    seed_data,
)

load_dotenv()

TERMINAL_STATUSES = {"READY", "NEED_INFO", "ESCALATE"}


# -----------------------------
# Streamlit UI
# -----------------------------


def build_workflow_mermaid() -> str:
    return """flowchart TD
    START([User Message]) --> CHAT[Streamlit Chat UI]
    CHAT --> PII[PIIMiddleware.redact]
    PII --> SAFETY{Safety checks}
    SAFETY -->|Emergency| EMERGENCY[Emergency response]
    SAFETY -->|Clinical / Out-of-scope| DEFER[Defer response]
    SAFETY -->|Continue| INTENT{Fast intent routing}

    INTENT -->|Cancel all| HITL[HITL approval queue]
    INTENT -->|Book new| CREATE_FLOW[Create flow]
    INTENT -->|Other / ambiguous| APPTS[list_appointments context]
    APPTS --> LLM[LangChain ChatOpenAI decision]
    LLM --> SELECTOR[LLMToolSelectorMiddleware.validate]

    SELECTOR -->|Need info| ASK[Ask follow-up]
    SELECTOR -->|Create / Reschedule| SLOTX[extract_slots_with_llm]
    SLOTX --> AWAIT[Awaiting state machine]
    CREATE_FLOW --> AWAIT
    ASK --> AWAIT

    SELECTOR -->|Tool action| HITL
    AWAIT -->|Collected args| HITL

    HITL -->|Approve| TOOLS[Execute tool]
    HITL -->|Reject| EMULATOR[LLMToolEmulatorMiddleware]

    TOOLS --> STORAGE[(SQLite storage)]
    STORAGE --> RESPOND[Assistant response + run log]
    EMULATOR --> RESPOND
    EMERGENCY --> RESPOND
    DEFER --> RESPOND
    RESPOND --> CHAT
    """


def _mermaid_safe(text: str) -> str:
    value = (text or "").replace('"', "'").replace("\n", " ").strip()
    return re.sub(r"\s{2,}", " ", value)


def build_runtime_trace_mermaid(run_log: Dict[str, Any]) -> str:
    trace = (run_log or {}).get("trace") or []
    if not trace:
        return ""

    lines = ["flowchart TD", '    START([Session Start])']
    prev_id = "START"

    for idx, entry in enumerate(trace):
        node_id = f"T{idx}"
        status = _mermaid_safe(entry.get("status", ""))
        path = _mermaid_safe(entry.get("path", ""))
        label = f"{idx + 1}. {path}"
        if status:
            label += f" [{status}]"
        lines.append(f'    {node_id}["{label}"]')
        lines.append(f"    {prev_id} --> {node_id}")
        prev_id = node_id

    final_status = _mermaid_safe((run_log or {}).get("terminal_status", ""))
    final_node = "END"
    end_label = f"Terminal: {final_status or 'unknown'}"
    lines.append(f'    {final_node}(["{end_label}"])')
    lines.append(f"    {prev_id} --> {final_node}")
    return "\n".join(lines)


def get_workflow_nodes_info() -> list[Dict[str, str]]:
    return [
        {
            "Node / Agent": "PIIMiddleware",
            "Type": "middleware",
            "Module": "agents/nodes/middleware.py",
            "Role": "Redacts phone, DOB, and email patterns before downstream handling.",
        },
        {
            "Node / Agent": "Safety checks",
            "Type": "guardrail",
            "Module": "agents/nodes/safety.py",
            "Role": "Detects emergency or clinical-advice requests and diverts to safe responses.",
        },
        {
            "Node / Agent": "Fast intent routing",
            "Type": "router",
            "Module": "agents/nodes/agent.py",
            "Role": "Short-circuits common intents like booking or cancel-all before LLM routing.",
        },
        {
            "Node / Agent": "ChatOpenAI decision",
            "Type": "agent",
            "Module": "agents/nodes/agent.py",
            "Role": "Produces structured JSON decision (action, tool, args, message).",
        },
        {
            "Node / Agent": "LLMToolSelectorMiddleware",
            "Type": "middleware",
            "Module": "agents/nodes/middleware.py",
            "Role": "Whitelists tool names and drops disallowed tool requests.",
        },
        {
            "Node / Agent": "Slot extraction",
            "Type": "agent helper",
            "Module": "agents/nodes/agent.py",
            "Role": "Extracts date/time and reason fields for create/reschedule flows.",
        },
        {
            "Node / Agent": "Awaiting state machine",
            "Type": "ui workflow",
            "Module": "app.py",
            "Role": "Tracks multi-turn collection of appointment selection, datetime, and reason.",
        },
        {
            "Node / Agent": "HITL approval queue",
            "Type": "approval",
            "Module": "app.py",
            "Role": "Requires user approval before executing cancel/create/reschedule actions.",
        },
        {
            "Node / Agent": "LLMToolEmulatorMiddleware",
            "Type": "middleware",
            "Module": "agents/nodes/middleware.py",
            "Role": "Returns a non-executed summary when a requested action is rejected.",
        },
        {
            "Node / Agent": "Storage tools",
            "Type": "tool layer",
            "Module": "agents/nodes/storage.py",
            "Role": "SQLite-backed appointment reads/writes and preparation instruction lookup.",
        },
    ]


def render_mermaid(mermaid_code: str, height: int = 560) -> None:
    escaped = html.escape(mermaid_code)
    components.html(
        f"""
        <div class="mermaid">
        {escaped}
        </div>
        <script type="module">
          import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
          mermaid.initialize({{ startOnLoad: true, securityLevel: 'loose', theme: 'default' }});
        </script>
        """,
        height=height,
        scrolling=True,
    )


def render_workflow_visualizer() -> None:
    run_log = st.session_state.get("run_log") or {}
    runtime_mermaid = build_runtime_trace_mermaid(run_log)
    static_mermaid = build_workflow_mermaid()
    with st.expander("Workflow Visualizer (Mermaid + Node Info)", expanded=True):
        if runtime_mermaid:
            st.caption("Runtime trace graph from the current session (`run_log.trace`).")
            render_mermaid(runtime_mermaid, height=420)
            st.download_button(
                "Download Runtime Mermaid (.mmd)",
                runtime_mermaid,
                file_name="appointment_agent_runtime_trace.mmd",
                mime="text/plain",
            )
            st.code(runtime_mermaid, language="mermaid")
            trace_rows = run_log.get("trace") or []
            st.markdown("**Runtime Trace Steps**")
            st.table(
                [
                    {
                        "#": idx + 1,
                        "status": row.get("status", ""),
                        "path": row.get("path", ""),
                        "ts": row.get("ts", ""),
                    }
                    for idx, row in enumerate(trace_rows[-20:])
                ]
            )
        else:
            st.info("No runtime trace yet in this session. Send a message first to generate one.")

        st.markdown("**Static Workflow (Reference)**")
        st.caption(
            "High-level diagram generated from the current Streamlit/LangChain app structure."
        )
        render_mermaid(static_mermaid)
        st.download_button(
            "Download Static Mermaid (.mmd)",
            static_mermaid,
            file_name="appointment_agent_workflow.mmd",
            mime="text/plain",
        )
        st.code(static_mermaid, language="mermaid")
        st.markdown("**Nodes / Agents**")
        st.table(get_workflow_nodes_info())


def render_login() -> Tuple[bool, Optional[str]]:
    st.subheader("Patient Login")
    with st.form("login_form"):
        last_name = st.text_input("Last Name", value="Smith")
        dob = st.text_input("Date of Birth (YYYY-MM-DD or YYYY/MM/DD)", value="1990-11-28")
        submitted = st.form_submit_button("Login")
    if submitted:
        normalized_dob = normalize_dob(dob.strip())
        matches = get_patients_by_last_name_dob(last_name.strip(), normalized_dob)
        if len(matches) == 1:
            patient = matches[0]
            st.session_state["logged_in"] = True
            st.session_state["patient_id"] = patient["patient_id"]
            st.success("Login successful")
            st.rerun()
            return True, patient["patient_id"]
        if len(matches) > 1:
            st.session_state["login_candidates"] = [dict(row) for row in matches]
            st.warning("Multiple matches found. Please select your profile below.")
        else:
            st.error("Invalid credentials")
    if st.session_state.get("login_candidates"):
        candidates = st.session_state["login_candidates"]
        labels = [f"{c['name']} • {mask_email(c.get('email'))} • {mask_phone(c.get('phone'))}" for c in candidates]
        selected = st.selectbox("Select your profile", labels, key="candidate_select")
        if st.button("Use selected profile"):
            idx = labels.index(selected)
            patient = candidates[idx]
            st.session_state["logged_in"] = True
            st.session_state["patient_id"] = patient["patient_id"]
            st.session_state["login_candidates"] = None
            st.success("Login successful")
            st.rerun()
    return False, None


def format_datetime_label(value: str) -> str:
    parsed = parse_datetime(value)
    if not parsed:
        return value
    return parsed.strftime("%Y-%m-%d %I:%M %p")


def mask_email(email: Optional[str]) -> str:
    if not email or "@" not in email:
        return ""
    name, domain = email.split("@", 1)
    if len(name) <= 2:
        masked = name[0] + "*"
    else:
        masked = name[0] + "*" * (len(name) - 2) + name[-1]
    return masked + "@" + domain


def mask_phone(phone: Optional[str]) -> str:
    if not phone:
        return ""
    digits = re.sub(r"\\D", "", phone)
    if len(digits) < 4:
        return "***"
    return "***-***-" + digits[-4:]


def normalize_dob(value: str) -> str:
    if not value:
        return value
    value = value.strip().replace("/", "-")
    try:
        return datetime.strptime(value, "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        return value


def has_explicit_time(text: str) -> bool:
    if not text:
        return False
    time_patterns = [
        r"\b\d{1,2}:\d{2}\b",
        r"\b\d{1,2}\s?(am|pm)\b",
        r"\b(noon|midnight)\b",
    ]
    return any(re.search(pat, text.lower()) for pat in time_patterns)


def merge_date_with_time(date_value: str, time_text: str) -> Optional[str]:
    if not date_value or not time_text:
        return None
    base = parse_datetime(date_value)
    if not base:
        return None
    time_parsed = parse_datetime(time_text)
    if not time_parsed:
        return None
    merged = datetime(
        base.year,
        base.month,
        base.day,
        time_parsed.hour,
        time_parsed.minute,
        0,
    )
    return merged.strftime("%Y-%m-%dT%H:%M:%S")


def extract_reason(text: str) -> Optional[str]:
    if not text:
        return None
    patterns = [
        r"\bfor\s+(.+)$",
        r"\bbecause\s+(.+)$",
        r"\babout\s+(.+)$",
        r"\bregarding\s+(.+)$",
    ]
    cleaned = text.strip()
    for pat in patterns:
        match = re.search(pat, cleaned, flags=re.IGNORECASE)
        if match:
            reason = match.group(1).strip().rstrip(".")
            if reason:
                return reason
    return None


def sanitize_reason(reason: Optional[str]) -> Optional[str]:
    if not reason:
        return None
    cleaned = reason.strip().strip(".")
    low = cleaned.lower()
    if any(
        phrase in low
        for phrase in [
            "reschedule",
            "rescheduling",
            "schedule",
            "scheduling",
            "appointment",
            "change my appointment",
            "book an appointment",
        ]
    ):
        return None
    cleaned = re.sub(r"^(for|because|regarding|about)\s+", "", cleaned, flags=re.IGNORECASE)
    # Remove obvious date/time fragments that may have been included
    cleaned = re.sub(r"\b\d{1,2}:\d{2}\b", "", cleaned)
    cleaned = re.sub(r"\b\d{1,2}\s?(am|pm)\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b\d{1,2}(st|nd|rd|th)\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b\d{4}\b", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned if cleaned else None


def update_run_log(terminal_status: str, decision_path: str, final_response: str) -> None:
    if terminal_status not in TERMINAL_STATUSES:
        terminal_status = "NEED_INFO"
    run_id = st.session_state.get("run_log", {}).get("run_id") or datetime.utcnow().isoformat()
    trace = st.session_state.get("run_log", {}).get("trace") or []
    trace.append(
        {
            "ts": datetime.utcnow().isoformat(),
            "status": terminal_status,
            "path": decision_path,
        }
    )
    st.session_state["run_log"] = {
        "run_id": run_id,
        "terminal_status": terminal_status,
        "decision_path": decision_path,
        "final_response": final_response,
        "trace": trace,
    }


def show_session_status() -> None:
    run_log = st.session_state.get("run_log") or {}
    if not run_log:
        st.sidebar.info("No session status available yet.")
        return
    st.sidebar.subheader("Session Status")
    st.sidebar.write(f"Run ID: {run_log.get('run_id', '')}")
    st.sidebar.write(f"Terminal Status: {run_log.get('terminal_status', '')}")
    st.sidebar.write(f"Decision Path: {run_log.get('decision_path', '')}")
    st.sidebar.write("Final Response:")
    st.sidebar.code(run_log.get("final_response", ""))
    st.sidebar.write("Trace:")
    trace = run_log.get("trace") or []
    for entry in trace[-10:]:
        st.sidebar.write(f"{entry.get('ts','')} | {entry.get('status','')} | {entry.get('path','')}")


def extract_from_to_dates(text: str) -> Tuple[Optional[str], Optional[str]]:
    if not text:
        return None, None
    match = re.search(r"from\\s+(.+?)\\s+to\\s+(.+)", text, flags=re.IGNORECASE)
    if not match:
        return None, None
    return match.group(1).strip(), match.group(2).strip()


def is_affirmative(text: str) -> bool:
    return text.strip().lower() in {"yes", "y", "yep", "yeah", "correct", "confirm", "ok", "okay"}


def is_negative(text: str) -> bool:
    return text.strip().lower() in {"no", "n", "nope", "nah"}


def find_appointment_match(patient_id: str, text: str) -> Optional[str]:
    if not text:
        return None
    appts = list_appointments(patient_id)
    if not appts:
        return None
    # Try matching by date
    parsed = parse_datetime(text)
    if parsed:
        target_date = parsed.strftime("%Y-%m-%d")
        date_matches = [
            appt for appt in appts if (appt["date_time"] or "").startswith(target_date)
        ]
        if len(date_matches) == 1:
            return date_matches[0]["appointment_id"]
    # Try matching by reason substring
    low = text.lower()
    reason_matches = [appt for appt in appts if (appt["reason"] or "").lower() in low]
    if len(reason_matches) == 1:
        return reason_matches[0]["appointment_id"]
    return None


def render_dashboard(patient_id: str) -> None:
    st.subheader("Patient Dashboard")
    patient = get_patient_by_id(patient_id) if patient_id else None
    if patient:
        st.markdown("**Profile**")
        st.write(f"Name: {patient['name']}")
        st.write(f"Email: {mask_email(patient['email']) if patient['email'] else ''}")
        st.write(f"Phone: {mask_phone(patient['phone']) if 'phone' in patient.keys() else ''}")
        st.write(f"DOB: {patient['dob']}")
    appts = list_appointments(patient_id)
    if appts:
        for appt in appts:
            reason = appt["reason"] or "General visit"
            label = f"{format_datetime_label(appt['date_time'])} {TIMEZONE_LABEL} — {reason}"
            with st.popover(label):
                st.write(f"Appointment ID: {appt['appointment_id']}")
                st.write(f"Date/Time: {format_datetime_label(appt['date_time'])} {TIMEZONE_LABEL}")
                st.write(f"Location: {appt['location']}")
                st.write(f"Reason: {reason}")
                if appt["notes"]:
                    st.write(f"Notes: {appt['notes']}")
                if appt["provider"]:
                    st.write(f"Provider: {appt['provider']}")
    else:
        st.info("No upcoming appointments.")


def render_chat(patient_id: str, llm: ChatOpenAI) -> None:
    pii = PIIMiddleware()
    selector = LLMToolSelectorMiddleware(
        [
            "list_appointments",
            "cancel_appointment",
            "cancel_all_appointments",
            "reschedule_appointment",
            "create_appointment",
            "get_preparation_instructions",
        ]
    )
    emulator = LLMToolEmulatorMiddleware()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "pending_action" not in st.session_state:
        st.session_state["pending_action"] = None
    if "last_decision" not in st.session_state:
        st.session_state["last_decision"] = None
    if "awaiting" not in st.session_state:
        st.session_state["awaiting"] = None
    if "run_log" not in st.session_state:
        st.session_state["run_log"] = {}
    if "show_workflow_visualizer" not in st.session_state:
        st.session_state["show_workflow_visualizer"] = False

    debug = st.sidebar.checkbox("Debug", value=False)
    if debug:
        st.sidebar.write("Last decision:")
        st.sidebar.json(st.session_state.get("last_decision"))
    if st.sidebar.button("Session Status"):
        show_session_status()
    if st.sidebar.button("Workflow Visualizer"):
        st.session_state["show_workflow_visualizer"] = not st.session_state["show_workflow_visualizer"]

    if st.session_state["show_workflow_visualizer"]:
        render_workflow_visualizer()

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    awaiting = st.session_state["awaiting"]
    if awaiting and awaiting.get("type") == "select_appointment":
        data = awaiting.get("data", {})
        appts = list_appointments(patient_id)
        options = []
        for appt in appts:
            reason = appt["reason"] or "General visit"
            label = f"{format_datetime_label(appt['date_time'])} {TIMEZONE_LABEL} — {reason}"
            options.append((label, appt["appointment_id"]))
        if not options:
            st.session_state["messages"].append(
                {"role": "assistant", "content": "No upcoming appointments found."}
            )
            st.session_state["awaiting"] = None
            st.rerun()
            return
        labels = [opt[0] for opt in options]
        selected_label = st.selectbox("Select an appointment", labels, key="select_appt")
        if st.button("Use selected appointment"):
            selected_id = dict(options)[selected_label]
            data["appointment_id"] = selected_id
            next_type = data.get("next")
            if data.get("tool") == "cancel_appointment":
                st.session_state["awaiting"] = None
                st.session_state["pending_action"] = {
                    "tool": "cancel_appointment",
                    "args": {"appointment_id": selected_id},
                    "rationale": "Cancel request received.",
                }
                st.session_state["messages"].append(
                    {"role": "assistant", "content": "Please review and approve the cancellation."}
                )
                log_event(patient_id, "hitl", {"pending": st.session_state["pending_action"]}, "pending")
                st.rerun()
                return
            st.session_state["awaiting"] = {"type": next_type, "data": data}
            st.rerun()
            return

    if st.session_state["pending_action"]:
        pending = st.session_state["pending_action"]
        st.warning("This action requires approval:")
        tool_label = pending.get("tool", "")
        args = pending.get("args", {})
        if tool_label == "cancel_appointment":
            summary = f"Cancel appointment {args.get('appointment_id')}."
        elif tool_label == "cancel_all_appointments":
            summary = "Cancel all upcoming appointments."
        elif tool_label == "reschedule_appointment":
            summary = (
                f"Reschedule appointment {args.get('appointment_id')} to "
                f"{format_datetime_label(args.get('new_datetime', ''))} {TIMEZONE_LABEL}."
            )
        elif tool_label == "create_appointment":
            summary = (
                f"Create a new appointment on {format_datetime_label(args.get('date_time', ''))} "
                f"{TIMEZONE_LABEL} at {args.get('location', 'Downtown Clinic')}."
            )
        elif tool_label == "get_preparation_instructions":
            summary = "Provide preparation instructions for the appointment."
        else:
            summary = "Proceed with the requested action."
        st.write(summary)
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Approve"):
                result = execute_tool(pending)
                st.session_state["messages"].append({"role": "assistant", "content": result})
                log_event(patient_id, "hitl", {"pending": pending}, "approved")
                st.session_state["pending_action"] = None
                update_run_log("READY", "hitl_approved", result)
                st.rerun()
        with col2:
            if st.button("Reject"):
                result = emulator.emulate(pending["tool"], pending["args"])
                st.session_state["messages"].append({"role": "assistant", "content": result})
                log_event(patient_id, "hitl", {"pending": pending}, "rejected")
                st.session_state["pending_action"] = None
                update_run_log("READY", "hitl_rejected", result)
                st.rerun()

    user_message = st.chat_input("Ask about appointments, schedule, reschedule, cancel, or request instructions")
    if user_message:
        st.session_state["messages"].append({"role": "user", "content": user_message})
        awaiting = st.session_state["awaiting"]
        if awaiting:
            await_type = awaiting.get("type")
            data = awaiting.get("data", {})
            if await_type == "select_appointment":
                matched_id = find_appointment_match(patient_id, user_message)
                if matched_id:
                    data["appointment_id"] = matched_id
                    next_type = data.get("next")
                    if data.get("tool") == "cancel_appointment":
                        st.session_state["awaiting"] = None
                        st.session_state["pending_action"] = {
                            "tool": "cancel_appointment",
                            "args": {"appointment_id": matched_id},
                            "rationale": "Cancel request received.",
                        }
                        st.session_state["messages"].append(
                            {"role": "assistant", "content": "Please review and approve the cancellation."}
                        )
                        log_event(patient_id, "hitl", {"pending": st.session_state["pending_action"]}, "pending")
                        st.rerun()
                        return
                    st.session_state["awaiting"] = {"type": next_type, "data": data}
                    st.rerun()
                    return
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": "Please select an appointment from the dropdown above.",
                    }
                )
                st.rerun()
                return
            if await_type == "create_location":
                data["location"] = "Downtown Clinic"
                st.session_state["awaiting"] = {"type": "create_reason", "data": data}
                st.session_state["messages"].append(
                    {"role": "assistant", "content": "What is the medical reason for the appointment?"}
                )
                st.rerun()
                return
            if await_type == "confirm_datetime":
                # If the user provided a new time/date instead of yes/no, update and re-confirm.
                extracted = extract_slots_with_llm(llm, user_message)
                if data.get("flow") == "reschedule":
                    new_dt = extracted.get("new_datetime") or extracted.get("date_time")
                    if not new_dt and has_explicit_time(user_message) and data.get("new_datetime"):
                        new_dt = merge_date_with_time(data.get("new_datetime"), user_message)
                    if not new_dt and has_explicit_time(user_message) and data.get("new_datetime"):
                        new_dt = merge_date_with_time(data.get("new_datetime"), user_message)
                    if new_dt:
                        data["new_datetime"] = new_dt
                        st.session_state["awaiting"] = {"type": "confirm_datetime", "data": data}
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": f"I heard {format_datetime_label(data['new_datetime'])} {TIMEZONE_LABEL}. Is that correct?",
                            }
                        )
                        st.rerun()
                        return
                if data.get("flow") == "create":
                    new_dt = extracted.get("date_time") or extracted.get("new_datetime")
                    if not new_dt and has_explicit_time(user_message) and data.get("date_time"):
                        new_dt = merge_date_with_time(data.get("date_time"), user_message)
                    if not new_dt and has_explicit_time(user_message) and data.get("date_time"):
                        new_dt = merge_date_with_time(data.get("date_time"), user_message)
                    if new_dt:
                        data["date_time"] = new_dt
                        st.session_state["awaiting"] = {"type": "confirm_datetime", "data": data}
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": f"I heard {format_datetime_label(data['date_time'])} {TIMEZONE_LABEL}. Is that correct?",
                            }
                        )
                        st.rerun()
                        return
                if is_affirmative(user_message):
                    flow = data.get("flow")
                    data["datetime_confirmed"] = True
                    if flow == "reschedule":
                        if not data.get("reason"):
                            st.session_state["awaiting"] = {"type": "reschedule_reason", "data": data}
                            st.session_state["messages"].append(
                                {"role": "assistant", "content": "What is the medical reason for the appointment?"}
                            )
                            st.rerun()
                            return
                        st.session_state["awaiting"] = None
                        st.session_state["pending_action"] = {
                            "tool": "reschedule_appointment",
                            "args": data,
                            "rationale": "Reschedule request received.",
                        }
                        st.session_state["messages"].append(
                            {"role": "assistant", "content": "Got it. Please review and approve the reschedule request."}
                        )
                        log_event(patient_id, "hitl", {"pending": st.session_state["pending_action"]}, "pending")
                        st.rerun()
                        return
                    if flow == "create":
                        if not data.get("reason"):
                            st.session_state["awaiting"] = {"type": "create_reason", "data": data}
                            st.session_state["messages"].append(
                                {"role": "assistant", "content": "What is the medical reason for the appointment?"}
                            )
                            st.rerun()
                            return
                        st.session_state["awaiting"] = None
                        st.session_state["pending_action"] = {
                            "tool": "create_appointment",
                            "args": data,
                            "rationale": "New appointment request received.",
                        }
                        st.session_state["messages"].append(
                            {"role": "assistant", "content": "Got it. Please review and approve the new appointment."}
                        )
                        log_event(patient_id, "hitl", {"pending": st.session_state["pending_action"]}, "pending")
                        st.rerun()
                        return
                if is_negative(user_message):
                    flow = data.get("flow")
                    st.session_state["awaiting"] = {
                        "type": "reschedule_datetime" if flow == "reschedule" else "create_datetime",
                        "data": data,
                    }
                    st.session_state["messages"].append(
                        {"role": "assistant", "content": "Okay. What date and time should it be?"}
                    )
                    st.rerun()
                    return
                st.session_state["messages"].append(
                    {"role": "assistant", "content": "Please reply yes or no to confirm the date and time."}
                )
                st.rerun()
                return
            if await_type == "reschedule_datetime":
                extracted = extract_slots_with_llm(llm, user_message)
                if extracted.get("new_datetime"):
                    data["new_datetime"] = extracted.get("new_datetime")
                if extracted.get("reason"):
                    data["reason"] = extracted.get("reason")
                    if emergency_keyword_match(data["reason"]):
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": "If this is an emergency, please call your local emergency number or go to the ER right away.",
                            }
                        )
                        st.session_state["awaiting"] = None
                        st.rerun()
                        return
                    if defer_keyword_match(data["reason"]):
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": "I can't provide medical advice. For clinical questions, please contact your provider. I can help with scheduling, rescheduling, canceling appointments, or preparation instructions.",
                            }
                        )
                        st.session_state["awaiting"] = None
                        st.rerun()
                        return
                parsed = parse_datetime(user_message)
                if not parsed:
                    parsed = parse_datetime(data.get("new_datetime", ""))
                if not parsed:
                    response = "Please provide the new date and time (e.g., 2026-03-12 10:00)."
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    update_run_log("NEED_INFO", "await_datetime_reschedule", response)
                    st.rerun()
                    return
                if not (has_explicit_time(user_message) or has_explicit_time(data.get("new_datetime", ""))):
                    response = "What time should the appointment be scheduled for?"
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    update_run_log("NEED_INFO", "await_time_reschedule", response)
                    st.rerun()
                    return
                if not is_valid_work_time(parsed):
                    response = (
                        f"Reschedules are available weekdays between 09:00 and 17:00 {TIMEZONE_LABEL}. "
                        "Please provide another time."
                    )
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    update_run_log("NEED_INFO", "invalid_time_reschedule", response)
                    st.rerun()
                    return
                data["new_datetime"] = parsed.strftime("%Y-%m-%dT%H:%M:%S")
                st.session_state["awaiting"] = {"type": "confirm_datetime", "data": {**data, "flow": "reschedule"}}
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": f"I heard {format_datetime_label(data['new_datetime'])} {TIMEZONE_LABEL}. Is that correct?",
                    }
                )
                update_run_log(
                    "NEED_INFO",
                    "confirm_datetime_reschedule",
                    f"I heard {format_datetime_label(data['new_datetime'])} {TIMEZONE_LABEL}. Is that correct?",
                )
                st.rerun()
                return
            if await_type == "reschedule_reason":
                if emergency_keyword_match(user_message) and not non_emergency_override(user_message):
                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": "If this is an emergency, please call your local emergency number or go to the ER right away.",
                        }
                    )
                    st.session_state["awaiting"] = None
                    update_run_log(
                        "ESCALATE",
                        "emergency_reason_reschedule",
                        "If this is an emergency, please call your local emergency number or go to the ER right away.",
                    )
                    st.rerun()
                    return
                if defer_keyword_match(user_message):
                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": "I can't provide medical advice. For clinical questions, please contact your provider. I can help with scheduling, rescheduling, canceling appointments, or preparation instructions.",
                        }
                    )
                    st.session_state["awaiting"] = None
                    update_run_log(
                        "NEED_INFO",
                        "defer_reason_reschedule",
                        "I can't provide medical advice. For clinical questions, please contact your provider. I can help with scheduling, rescheduling, canceling appointments, or preparation instructions.",
                    )
                    st.rerun()
                    return
                data["reason"] = user_message.strip()
                if data.get("datetime_confirmed"):
                    st.session_state["awaiting"] = None
                    st.session_state["pending_action"] = {
                        "tool": "reschedule_appointment",
                        "args": data,
                        "rationale": "Reschedule request received.",
                    }
                    st.session_state["messages"].append(
                        {"role": "assistant", "content": "Got it. Please review and approve the reschedule request."}
                    )
                    log_event(patient_id, "hitl", {"pending": st.session_state["pending_action"]}, "pending")
                    update_run_log(
                        "READY",
                        "reschedule_ready_for_hitl",
                        "Got it. Please review and approve the reschedule request.",
                    )
                    st.rerun()
                    return
                st.session_state["awaiting"] = {"type": "confirm_datetime", "data": {**data, "flow": "reschedule"}}
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": f"I heard {format_datetime_label(data.get('new_datetime',''))} {TIMEZONE_LABEL}. Is that correct?",
                    }
                )
                update_run_log(
                    "NEED_INFO",
                    "confirm_datetime_reschedule",
                    f"I heard {format_datetime_label(data.get('new_datetime',''))} {TIMEZONE_LABEL}. Is that correct?",
                )
                st.rerun()
                return
            if await_type == "create_datetime":
                extracted = extract_slots_with_llm(llm, user_message)
                if extracted.get("date_time"):
                    data["date_time"] = extracted.get("date_time")
                if extracted.get("reason"):
                    data["reason"] = extracted.get("reason")
                    if emergency_keyword_match(data["reason"]):
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": "If this is an emergency, please call your local emergency number or go to the ER right away.",
                            }
                        )
                        st.session_state["awaiting"] = None
                        st.rerun()
                        return
                    if defer_keyword_match(data["reason"]):
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": "I can't provide medical advice. For clinical questions, please contact your provider. I can help with scheduling, rescheduling, canceling appointments, or preparation instructions.",
                            }
                        )
                        st.session_state["awaiting"] = None
                        st.rerun()
                        return
                parsed = parse_datetime(user_message)
                if not parsed:
                    parsed = parse_datetime(data.get("date_time", ""))
                    if not parsed:
                        response = "Please provide the appointment date and time (e.g., 2026-03-12 10:00)."
                        st.session_state["messages"].append({"role": "assistant", "content": response})
                        update_run_log("NEED_INFO", "await_datetime_create", response)
                        st.rerun()
                        return
                if not (has_explicit_time(user_message) or has_explicit_time(data.get("date_time", ""))):
                    response = "What time should the appointment be scheduled for?"
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    update_run_log("NEED_INFO", "await_time_create", response)
                    st.rerun()
                    return
                if not is_valid_work_time(parsed):
                    response = (
                        f"Appointments are available weekdays between 09:00 and 17:00 {TIMEZONE_LABEL}. "
                        "Please provide another time."
                    )
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    update_run_log("NEED_INFO", "invalid_time_create", response)
                    st.rerun()
                    return
                data["date_time"] = parsed.strftime("%Y-%m-%dT%H:%M:%S")
                data["location"] = "Downtown Clinic"
                st.session_state["awaiting"] = {"type": "confirm_datetime", "data": {**data, "flow": "create"}}
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": f"I heard {format_datetime_label(data['date_time'])} {TIMEZONE_LABEL}. Is that correct?",
                    }
                )
                update_run_log(
                    "NEED_INFO",
                    "confirm_datetime_create",
                    f"I heard {format_datetime_label(data['date_time'])} {TIMEZONE_LABEL}. Is that correct?",
                )
                st.rerun()
                return
            if await_type == "create_reason":
                if emergency_keyword_match(user_message) and not non_emergency_override(user_message):
                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": "If this is an emergency, please call your local emergency number or go to the ER right away.",
                        }
                    )
                    st.session_state["awaiting"] = None
                    update_run_log(
                        "ESCALATE",
                        "emergency_reason_create",
                        "If this is an emergency, please call your local emergency number or go to the ER right away.",
                    )
                    st.rerun()
                    return
                if defer_keyword_match(user_message):
                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": "I can't provide medical advice. For clinical questions, please contact your provider. I can help with scheduling, rescheduling, canceling appointments, or preparation instructions.",
                        }
                    )
                    st.session_state["awaiting"] = None
                    update_run_log(
                        "NEED_INFO",
                        "defer_reason_create",
                        "I can't provide medical advice. For clinical questions, please contact your provider. I can help with scheduling, rescheduling, canceling appointments, or preparation instructions.",
                    )
                    st.rerun()
                    return
                data["reason"] = user_message.strip()
                if data.get("datetime_confirmed"):
                    st.session_state["awaiting"] = None
                    st.session_state["pending_action"] = {
                        "tool": "create_appointment",
                        "args": data,
                        "rationale": "New appointment request received.",
                    }
                    st.session_state["messages"].append(
                        {"role": "assistant", "content": "Got it. Please review and approve the new appointment."}
                    )
                    log_event(patient_id, "hitl", {"pending": st.session_state["pending_action"]}, "pending")
                    update_run_log(
                        "READY",
                        "create_ready_for_hitl",
                        "Got it. Please review and approve the new appointment.",
                    )
                    st.rerun()
                    return
                st.session_state["awaiting"] = {"type": "confirm_datetime", "data": {**data, "flow": "create"}}
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": f"I heard {format_datetime_label(data.get('date_time',''))} {TIMEZONE_LABEL}. Is that correct?",
                    }
                )
                update_run_log(
                    "NEED_INFO",
                    "confirm_datetime_create",
                    f"I heard {format_datetime_label(data.get('date_time',''))} {TIMEZONE_LABEL}. Is that correct?",
                )
                st.rerun()
                return
        try:
            decision = handle_user_message(patient_id, user_message, llm, selector, pii)
        except Exception as exc:
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": "An internal error occurred while processing your request.",
                }
            )
            if debug:
                st.sidebar.error(str(exc))
            st.rerun()
            return
        st.session_state["last_decision"] = decision.__dict__
        response = decision.message

        if decision.action == "emergency":
            st.session_state["messages"].append({"role": "assistant", "content": response})
            update_run_log("ESCALATE", "emergency_detected", response)
        elif decision.action == "defer":
            st.session_state["messages"].append({"role": "assistant", "content": response})
            update_run_log("NEED_INFO", "deferred", response)
        elif decision.action == "ask":
            st.session_state["messages"].append({"role": "assistant", "content": response})
            update_run_log("NEED_INFO", "needs_info", response)
        elif decision.action == "tool":
            tool_name = decision.tool
            args = decision.args
            inferred_reason = sanitize_reason(extract_reason(user_message))
            extracted = extract_slots_with_llm(llm, user_message)

            if "new_date_time" in args and "new_datetime" not in args:
                args["new_datetime"] = args.pop("new_date_time")
            if "date_time" not in args and "datetime" in args:
                args["date_time"] = args.pop("datetime")
            if "new_datetime" not in args and extracted.get("new_datetime"):
                args["new_datetime"] = extracted.get("new_datetime")
            if "date_time" not in args and extracted.get("date_time"):
                args["date_time"] = extracted.get("date_time")
            if "reason" not in args and extracted.get("reason"):
                args["reason"] = sanitize_reason(extracted.get("reason"))

            if tool_name == "list_appointments":
                args["patient_id"] = patient_id
            if tool_name == "create_appointment":
                args["patient_id"] = patient_id
            if tool_name == "cancel_all_appointments":
                args["patient_id"] = patient_id

            if tool_name in ("cancel_appointment", "reschedule_appointment"):
                appt_id = args.get("appointment_id")
                if not appt_id:
                    appts = list_appointments(patient_id)
                    if len(appts) == 1:
                        appt_id = appts[0]["appointment_id"]
                        args["appointment_id"] = appt_id
                    else:
                        next_step = "reschedule_datetime" if tool_name == "reschedule_appointment" else None
                        st.session_state["awaiting"] = {
                            "type": "select_appointment",
                            "data": {"tool": tool_name, "next": next_step},
                        }
                        response = "Please select which appointment you'd like to update from the dropdown."
                        st.session_state["messages"].append({"role": "assistant", "content": response})
                        st.rerun()
                        return
                appt = get_appointment(appt_id)
                if not appt or appt["patient_id"] != patient_id:
                    response = "I couldn't find that appointment. Please check the appointment ID."
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    st.rerun()
                    return

            if tool_name == "reschedule_appointment":
                from_text, to_text = extract_from_to_dates(user_message)
                if from_text and not args.get("appointment_id"):
                    from_parsed = parse_datetime(from_text)
                    if from_parsed:
                        target_date = from_parsed.strftime("%Y-%m-%d")
                        appts = list_appointments(patient_id)
                        matches = [
                            appt for appt in appts if (appt["date_time"] or "").startswith(target_date)
                        ]
                        if len(matches) == 1:
                            args["appointment_id"] = matches[0]["appointment_id"]
                if to_text and not args.get("new_datetime"):
                    to_parsed = parse_datetime(to_text)
                    if to_parsed:
                        args["new_datetime"] = to_parsed.strftime("%Y-%m-%dT%H:%M:%S")
                dt_value = args.get("new_datetime")
                if not args.get("reason") and inferred_reason:
                    args["reason"] = inferred_reason
                if args.get("reason"):
                    args["reason"] = sanitize_reason(args.get("reason"))
                if args.get("reason"):
                    if emergency_keyword_match(args["reason"]) and not non_emergency_override(args["reason"]):
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": "If this is an emergency, please call your local emergency number or go to the ER right away.",
                            }
                        )
                        st.rerun()
                        return
                    if defer_keyword_match(args["reason"]):
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": "I can't provide medical advice. For clinical questions, please contact your provider. I can help with scheduling, rescheduling, canceling appointments, or preparation instructions.",
                            }
                        )
                        st.rerun()
                        return
                parsed = parse_datetime(dt_value) if isinstance(dt_value, str) else None
                if not parsed:
                    st.session_state["awaiting"] = {
                        "type": "reschedule_datetime",
                        "data": {
                            "appointment_id": args.get("appointment_id"),
                            "reason": args.get("reason"),
                        },
                    }
                    response = "Please provide the new date and time for the reschedule (e.g., 2026-03-12 10:00)."
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    st.rerun()
                    return
                if not has_explicit_time(dt_value or ""):
                    response = "What time should the appointment be scheduled for?"
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    st.rerun()
                    return
                if not is_valid_work_time(parsed):
                    response = (
                        f"Reschedules are available weekdays between 09:00 and 17:00 {TIMEZONE_LABEL}. "
                        "Please provide another time."
                    )
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    st.rerun()
                    return
                args["new_datetime"] = parsed.strftime("%Y-%m-%dT%H:%M:%S")
                require_confirm = not (to_text and has_explicit_time(to_text))
                if require_confirm:
                    st.session_state["awaiting"] = {
                        "type": "confirm_datetime",
                        "data": {
                            "appointment_id": args.get("appointment_id"),
                            "new_datetime": args.get("new_datetime"),
                            "reason": args.get("reason"),
                            "flow": "reschedule",
                        },
                    }
                    response = f"I heard {format_datetime_label(args.get('new_datetime',''))} {TIMEZONE_LABEL}. Is that correct?"
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    st.rerun()
                    return
                # Date/time is clear; mark confirmed to avoid loops
                args["datetime_confirmed"] = True
                if not args.get("reason"):
                    st.session_state["awaiting"] = {
                        "type": "reschedule_reason",
                        "data": {
                            "appointment_id": args.get("appointment_id"),
                            "new_datetime": args.get("new_datetime"),
                            "datetime_confirmed": True,
                            "flow": "reschedule",
                        },
                    }
                    response = "What is the medical reason for the appointment?"
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    update_run_log("NEED_INFO", "await_reason_reschedule", response)
                    st.rerun()
                    return
                st.session_state["pending_action"] = {
                    "tool": "reschedule_appointment",
                    "args": args,
                    "rationale": "Reschedule request received.",
                }
                st.session_state["messages"].append(
                    {"role": "assistant", "content": "Got it. Please review and approve the reschedule request."}
                )
                log_event(patient_id, "hitl", {"pending": st.session_state["pending_action"]}, "pending")
                update_run_log("READY", "reschedule_ready_for_hitl", "Got it. Please review and approve the reschedule request.")
                st.rerun()
                return

            if tool_name == "create_appointment":
                dt_value = args.get("date_time")
                if not args.get("reason") and inferred_reason:
                    args["reason"] = inferred_reason
                if args.get("reason"):
                    args["reason"] = sanitize_reason(args.get("reason"))
                if args.get("reason"):
                    if emergency_keyword_match(args["reason"]) and not non_emergency_override(args["reason"]):
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": "If this is an emergency, please call your local emergency number or go to the ER right away.",
                            }
                        )
                        st.rerun()
                        return
                    if defer_keyword_match(args["reason"]):
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": "I can't provide medical advice. For clinical questions, please contact your provider. I can help with scheduling, rescheduling, canceling appointments, or preparation instructions.",
                            }
                        )
                        st.rerun()
                        return
                if dt_value:
                    parsed = parse_datetime(dt_value) if isinstance(dt_value, str) else None
                    if not parsed:
                        response = "Please provide the appointment date and time (e.g., 2026-03-12 10:00)."
                        st.session_state["messages"].append({"role": "assistant", "content": response})
                        st.session_state["awaiting"] = {"type": "create_datetime", "data": args}
                        st.rerun()
                        return
                    if not has_explicit_time(dt_value):
                        response = "What time should the appointment be scheduled for?"
                        st.session_state["messages"].append({"role": "assistant", "content": response})
                        st.session_state["awaiting"] = {"type": "create_datetime", "data": args}
                        st.rerun()
                        return
                    if not is_valid_work_time(parsed):
                        response = (
                            f"Appointments are available weekdays between 09:00 and 17:00 {TIMEZONE_LABEL}. "
                            "Please provide another time."
                        )
                        st.session_state["messages"].append({"role": "assistant", "content": response})
                        st.rerun()
                        return
                    args["date_time"] = parsed.strftime("%Y-%m-%dT%H:%M:%S")
                else:
                    st.session_state["awaiting"] = {"type": "create_datetime", "data": args}
                    response = "What date and time would you like to schedule?"
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    st.rerun()
                    return

                args["location"] = "Downtown Clinic"

                require_confirm = not has_explicit_time(user_message)
                if require_confirm:
                    st.session_state["awaiting"] = {
                        "type": "confirm_datetime",
                        "data": {
                            "date_time": args.get("date_time"),
                            "location": args.get("location"),
                            "reason": args.get("reason"),
                            "patient_id": patient_id,
                            "flow": "create",
                        },
                    }
                    response = f"I heard {format_datetime_label(args.get('date_time',''))} {TIMEZONE_LABEL}. Is that correct?"
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    st.rerun()
                    return
                # Date/time is clear; mark confirmed to avoid loops
                args["datetime_confirmed"] = True
                if not args.get("reason"):
                    st.session_state["awaiting"] = {"type": "create_reason", "data": args}
                    response = "What is the medical reason for the appointment?"
                    st.session_state["messages"].append({"role": "assistant", "content": response})
                    update_run_log("NEED_INFO", "await_reason_create", response)
                    st.rerun()
                    return
                st.session_state["pending_action"] = {
                    "tool": "create_appointment",
                    "args": args,
                    "rationale": "New appointment request received.",
                }
                st.session_state["messages"].append(
                    {"role": "assistant", "content": "Got it. Please review and approve the new appointment."}
                )
                log_event(patient_id, "hitl", {"pending": st.session_state["pending_action"]}, "pending")
                update_run_log("READY", "create_ready_for_hitl", "Got it. Please review and approve the new appointment.")
                st.rerun()
                return

            st.session_state["pending_action"] = {
                "tool": tool_name,
                "args": args,
                "rationale": response,
            }
            st.session_state["messages"].append(
                {"role": "assistant", "content": response + "\n\nPlease review and approve the action."}
            )
            log_event(patient_id, "hitl", {"pending": st.session_state["pending_action"]}, "pending")
        st.rerun()


def execute_tool(pending: Dict[str, Any]) -> str:
    tool = pending["tool"]
    args = pending["args"]
    if "new_date_time" in args and "new_datetime" not in args:
        args["new_datetime"] = args.pop("new_date_time")

    if tool == "list_appointments":
        appts = list_appointments(args.get("patient_id"))
        if not appts:
            return "No upcoming appointments."
        lines = []
        for appt in appts:
            lines.append(
                f"{appt['appointment_id']} | {appt['date_time']} {TIMEZONE_LABEL} | "
                f"{appt['location']} | {appt['reason']}"
            )
        return "\n".join(lines)

    if tool == "cancel_appointment":
        return cancel_appointment(args.get("appointment_id"))

    if tool == "reschedule_appointment":
        return reschedule_appointment(
            args.get("appointment_id"),
            args.get("new_datetime"),
            args.get("reason"),
        )

    if tool == "get_preparation_instructions":
        reason = args.get("reason", "")
        appt_id = args.get("appointment_id")
        if appt_id and not reason:
            appt = get_appointment(appt_id)
            if appt:
                reason = appt["reason"] or ""
        return get_preparation_instructions(reason)

    if tool == "cancel_all_appointments":
        return cancel_all_appointments(args.get("patient_id"))

    if tool == "create_appointment":
        return create_appointment(
            args.get("patient_id"),
            args.get("date_time"),
            args.get("location"),
            args.get("reason"),
            args.get("notes"),
        )

    return "Action could not be completed."


# -----------------------------
# App entry
# -----------------------------


def main() -> None:
    st.set_page_config(page_title="Appointment Agent", layout="wide")
    st.title("Appointment Agent")
    st.caption("Reschedule, cancel, or get preparation instructions with HITL approval.")

    init_db()
    if "seeded" not in st.session_state:
        st.session_state["seeded"] = False

    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False

    if not st.session_state["logged_in"]:
        if not st.session_state["seeded"]:
            seed_data()
            st.session_state["seeded"] = True
        render_login()
        return

    patient_id = st.session_state.get("patient_id")
    if not patient_id:
        st.session_state["logged_in"] = False
        return

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    col1, col2 = st.columns([1, 2])
    with col1:
        render_dashboard(patient_id)
    with col2:
        render_chat(patient_id, llm)


if __name__ == "__main__":
    main()
