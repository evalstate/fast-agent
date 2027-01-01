"""Disclosure changes should only rerender parts of the transcript that change."""

from unittest.mock import patch

import pytest

from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.widgets import (
    ImageBlockWidget,
    MinimalRollupWidget,
    SandboxCellWidget,
    SandboxStdoutWidget,
    ToolRowWidget,
    TurnReceiptWidget,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.terminal_images import ImageArtifact


@pytest.mark.asyncio
async def test_sealed_turn_only_toggles_receipt_and_plugin() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Check")
    reducer.start_tool_call("inspect", {}, tool_use_id="tool")
    reducer.finish_tool_call("tool", result_text="ok")
    reducer.add_image_block(ImageArtifact(b"image", "image/png", "preview"), caption="preview")
    reducer.add_plugin_post_turn("plugin report")
    app = WorkbenchApp(store=store, reducer=reducer)

    app.disclosure = "minimal"

    # Mount the plugin before the receipt arrives, without probing a real terminal.
    with patch("fast_agent.ui.live.widgets._create_live_image_bundle", return_value=None):
        async with app.run_test(size=(100, 40)) as pilot:
            assert app.query_one(ImageBlockWidget).display
            reducer.end_turn()
            app.sync_from_store()
            await pilot.pause()
            receipts = list(app.query(TurnReceiptWidget))
            assert len(receipts) == 2 and all(r.display for r in receipts)
            rollup = app.query_one(MinimalRollupWidget)
            tool = app.query_one(ToolRowWidget)
            with (
                patch.object(tool, "refresh_from_item", wraps=tool.refresh_from_item) as refresh,
                patch.object(rollup, "update_items", wraps=rollup.update_items) as regroup,
            ):
                app.set_disclosure("none")
                await pilot.pause()
                assert not any(r.display for r in receipts)
                app.set_disclosure("minimal")
                await pilot.pause()
                assert all(r.display for r in receipts)
                assert any("plugin report" in str(r.render()) for r in receipts)
                assert app.query_one(MinimalRollupWidget) is rollup and rollup.display
                refresh.assert_not_called()
                regroup.assert_not_called()


@pytest.mark.asyncio
async def test_cell_open_spacing_and_stdout_pointer_follow_visibility() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Check")
    reducer.start_sandbox_cell("cell", code="print(42)")
    reducer.finish_sandbox_cell(
        "cell", result_text="Script completed in 0.1s (0 calls)\nOutput:\n42"
    )
    app = WorkbenchApp(store=store, reducer=reducer)
    app.disclosure = "calm"
    async with app.run_test() as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        stdout = cell.query_one(SandboxStdoutWidget)
        assert cell.styles.margin.bottom == 1
        assert stdout.label.styles.pointer == "pointer"
        with patch.object(cell, "_render_header", wraps=cell._render_header) as render:
            cell.fold()
            await pilot.pause()
            # The resulting height-only layout change must not render the cell again.
            render.assert_called_once()
        assert cell.styles.margin.bottom == 0
        assert not cell.query(SandboxStdoutWidget)
        cell.toggle_expanded()
        await pilot.pause()
        restored = cell.query_one(SandboxStdoutWidget)
        assert restored is not stdout and restored.label.styles.pointer == "pointer"
