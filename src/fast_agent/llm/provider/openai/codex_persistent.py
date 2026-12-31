"""Codex OAuth Persistent is client-managed, unlike the hosted Responses clock."""

from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import AwareDatetime, BaseModel

from fast_agent.llm.provider.openai.responses_content import developer_message_item

# GPT-6.3 Astra's Codex model catalog, persistent_turn_budget. This is guidance
# for the model, not an extension of any user-supplied timeout or tool permission.
_BUDGET = timedelta(hours=24)
_REFRESH = timedelta(hours=12)
_MODE = """<persistent_mode>
Follow the user's task through to completion. Work in verifiable steps. When a step fails,
investigate and try another approach within scope. Check your results and address remaining
gaps before finishing. Keep the user informed of significant progress and incorporate their
steering as you work. Respect all user limits, approvals and stop requests. Stop when done,
blocked, or asked to stop. The 24-hour budget refreshes every 12 hours while you work.
Finish as soon as the user's task is complete.
</persistent_mode>"""
_END = (
    "Persistent mode has ended. The previous persistent instructions and deadline no longer apply."
)


def wire_effort(effort: str) -> str:
    # Codex calls this "disabled" on both create and configuration_update.
    return "disabled" if effort == "persistent" else effort


class PersistentStep(BaseModel):
    """Times used to reconstruct the same input prefix after history replay."""

    at: AwareDatetime
    deadline: AwareDatetime

    @classmethod
    def start(cls, previous: "PersistentStep | None") -> "PersistentStep":
        now = datetime.now(UTC).replace(microsecond=0)
        deadline = now + _BUDGET
        if previous and now < previous.deadline - _BUDGET + _REFRESH:
            deadline = previous.deadline
        return cls(at=now, deadline=deadline)


def persistent_context(
    previous: PersistentStep | None, step: PersistentStep | None
) -> list[dict[str, Any]]:
    if previous == step:
        return []
    if step is None:
        return [developer_message_item(_END)] if previous else []

    parts = []
    if previous is None:
        parts.append(_MODE)
    if previous is None or step.deadline != previous.deadline:
        parts.append(f"The task deadline is {step.deadline:%Y-%m-%d %H:%M:%S UTC}.")
    parts.append(
        f"<current_time_reminder>It is {step.at:%Y-%m-%d %H:%M:%S UTC}.</current_time_reminder>"
    )
    return [developer_message_item("\n".join(parts))]
