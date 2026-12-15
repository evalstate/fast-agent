"""Exercise legacy stdio list_changed notifications through the full agent runtime."""

import asyncio

import pytest


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tool_list_changes(fast_agent):
    @fast_agent.agent(name="test", servers=["dynamic_tool"])
    async def probe():
        async with fast_agent.run() as app:
            aggregator = app.test.aggregator

            def names() -> set[str]:
                # Read local state only: a list request here could mask a lost notification.
                return set(aggregator.tool_catalog().server_tool_names("dynamic_tool"))

            assert names() == {"check_weather"}
            for turn, expected in enumerate(
                ({"check_weather", "dynamic_tool"}, {"check_weather"}), start=1
            ):
                result = await app.test.send('***CALL_TOOL check_weather {"location":"Boston"}')
                assert "sunny" in result
                async with asyncio.timeout(5):
                    while names() != expected:
                        await asyncio.sleep(0.01)

                # Each tool invocation toggles the catalog and sends one notification.
                status = aggregator.cached_server_status()["dynamic_tool"]
                assert status.call_counts["tools/list"] == 1 + turn
                assert status.call_counts["resources/list"] == 1 + turn
                assert status.tool_call_count == turn
                assert status.tools_count == len(expected)

    await probe()
