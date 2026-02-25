import re
from typing import Any, Dict, List, Optional


class PIIMiddleware:
    def redact(self, text: str) -> str:
        if not text:
            return text
        text = re.sub(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b", "[REDACTED_PHONE]", text)
        text = re.sub(r"\b\d{2}/\d{2}/\d{4}\b", "[REDACTED_DOB]", text)
        text = re.sub(r"\b[\w.%-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[REDACTED_EMAIL]", text)
        return text


class LLMToolSelectorMiddleware:
    def __init__(self, allowed_tools: List[str]):
        self.allowed_tools = set(allowed_tools)

    def validate(self, tool_name: Optional[str]) -> Optional[str]:
        if tool_name in self.allowed_tools:
            return tool_name
        return None


class LLMToolEmulatorMiddleware:
    def emulate(self, tool_name: str, args: Dict[str, Any]) -> str:
        return (
            "Action not executed because it was not approved. "
            f"Requested action was `{tool_name}` with inputs {args}."
        )
