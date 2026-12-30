"""Simple form API for elicitation schemas without MCP wrappers."""

from typing import Any

from mcp_types import ElicitRequestedSchema

from fast_agent.human_input.form_fields import FormSchema
from fast_agent.utils.async_utils import run_sync


async def form(
    schema: FormSchema | ElicitRequestedSchema | dict[str, Any],
    message: str = "Please fill out the form",
    title: str = "Form Input",
) -> dict[str, Any] | None:
    """
    Simple form API that presents an elicitation form and returns results.

    Args:
        schema: FormSchema, ElicitRequestedSchema, or dict schema
        message: Message to display to the user
        title: Title for the form (used as agent_name)

    Returns:
        Dict with form data if accepted, None if cancelled/declined

    Example:
        from fast_agent.human_input.form_fields import FormSchema, string, email, integer

        schema = FormSchema(
            name=string("Name", "Your full name", min_length=2),
            email=email("Email", "Your email address"),
            age=integer("Age", "Your age", minimum=0, maximum=120)
        ).required("name", "email")

        result = await form(schema, "Please enter your information")
        if result:
            print(f"Name: {result['name']}, Email: {result['email']}")
    """
    from fast_agent.ui.elicitation_form import show_simple_elicitation_form

    action, result = await show_simple_elicitation_form(
        schema=schema.to_schema() if isinstance(schema, FormSchema) else schema,
        message=message,
        agent_name=title,
        server_name="",
    )
    return result if action == "accept" else None


def form_sync(
    schema: FormSchema | ElicitRequestedSchema | dict[str, Any],
    message: str = "Please fill out the form",
    title: str = "Form Input",
) -> dict[str, Any] | None:
    """
    Synchronous wrapper for the form function.

    Use await form(...) inside a Live callback on its host event loop.
    A synchronous call on that thread raises RuntimeError so Live can process input.

    Args:
        schema: FormSchema, ElicitRequestedSchema, or dict schema
        message: Message to display to the user
        title: Title for the form (used as agent_name)

    Returns:
        Dict with form data if accepted, None if cancelled/declined
    """
    from fast_agent.human_input.elicitation_handler import on_live_prompt_thread

    if on_live_prompt_thread():
        raise RuntimeError("Use await form(...) on the Live event loop so it can process input.")
    return run_sync(form, schema, message, title)


# Convenience function with a shorter name
async def ask(
    schema: FormSchema | ElicitRequestedSchema | dict[str, Any],
    message: str = "Please provide the requested information",
) -> dict[str, Any] | None:
    """
    Short alias for form() function.

    Example:
        from fast_agent.human_input.form_fields import FormSchema, string, email

        schema = FormSchema(
            name=string("Name", "Your name"),
            email=email("Email", "Your email")
        ).required("name")

        result = await ask(schema, "What's your info?")
    """
    return await form(schema, message)
