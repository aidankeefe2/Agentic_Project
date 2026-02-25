# Appointment Agent

Agentic appointment assistant with HITL approval, middleware, and safety controls. Built with Streamlit, LangChain, and OpenAI.

## Features
- Patient login with SQLite-backed records
- Dashboard profile (masked email/phone)
- Appointment list with detail popovers
- Chat interface with agentic actions:
  - Schedule new appointments
  - Reschedule appointments
  - Cancel single or all appointments
  - Request preparation instructions
- HITL (approve/reject) for any action
- Safety rules for emergency escalation and deferral
- Middleware examples (PII redaction, tool selection, tool emulation)
- Session Status button with trace output

## Quick Start
1. Create `.env` in the project root:
```
OPENAI_API_KEY=sk-...
```
2. Install dependencies:
```
python -m pip install -e .
```
3. Run the app:
```
streamlit run app.py
```

## Login
Login uses **Last Name + DOB** (derived from full name). Duplicate names are allowed; if multiple matches exist, you will be prompted to select a profile.

**Seeded demo account**
- Name: John Smith
- Last Name: `Smith`
- DOB: `1990-11-28`
- Email: `johnsmith@gmail.com`
- Phone: `(902) 123-4567`

## Seed Data
On first login, the app seeds **three appointments** for the demo user (if none exist). If you delete all appointments, they will not automatically regenerate during the session.

## Project Structure
- `app.py` Streamlit UI and HITL flow
- `agents/nodes/agent.py` LLM decisioning and routing
- `agents/nodes/storage.py` SQLite models and operations
- `agents/nodes/safety.py` Emergency/deferral rules
- `agents/nodes/middleware.py` Middleware examples
- `agents/nodes/config.py` App constants

## Safety and Compliance
- The agent does not provide clinical advice.
- Emergency terms trigger escalation with a prompt to contact emergency services or go to the ER.
- Out-of-scope medical requests trigger deferral.
- Non-emergency overrides (e.g., “muscular”) prevent auto-escalation.

## Session Status Button
In the UI sidebar, click **Session Status** to show the latest run summary for the current session.
Terminal status values: `READY`, `NEED_INFO`, `ESCALATE`.
Included fields:
- Final client-facing response
- Verifiable execution evidence (Run ID, terminal status, decision path label)
- Trace steps (recent status/path entries)

Logs avoid exposing sensitive values. If identifiers are shown, they should be masked.

## Audit Log Export
Use `audit.py` to export the `audit_log` table from `appointments.db` into a CSV.

Run:
```
python audit.py
```

Options:
```
python audit.py --db appointments.db --out audit_log.csv
```

The CSV includes `log_id`, `patient_id`, `event_type`, `payload`, `status`, and `created_at`.

Example output snippet:
```
log_id,patient_id,event_type,payload,status,created_at
6a3a85e5-440e-464a-b8e1-363827f052ca,P-1001,user_message,"{\"message\": \"Can I reschedule my appointment?\", \"decision\": {\"action\": \"tool\", \"tool\": \"reschedule_appointment\", \"args\": {\"appointment_id\": \"...\"}, \"message\": \"Please provide the new date and time you'd like to reschedule your appointment to.\", \"escalation\": null}}",processed,2026-02-24T18:21:18.913473
...
```

## Troubleshooting
- **OpenAI key error**: Ensure `OPENAI_API_KEY` is set in `.env` or exported in your shell.
- **DB reset**: Delete `appointments.db` to regenerate seed data on next login.
- **Duplicate logins**: If multiple users share the same last name + DOB, select the correct profile from the dropdown.

## Notes / Limitations
- Appointment times are limited to weekdays 09:00–17:00 AST.
- Natural language parsing is best-effort and may ask for clarification.
- Reason extraction is sanitized to avoid dates/times being misinterpreted as medical reasons.
- LinkedIn Demo: https://www.linkedin.com/posts/aidan-keefe-9a91011ba_for-a-class-assignment-i-wanted-to-learn-activity-7432504258333294592-M1vk?utm_source=share&utm_medium=member_desktop&rcm=ACoAADLquFEBfbDBtNyQE7dxd6bcoedMZnIqsJM
