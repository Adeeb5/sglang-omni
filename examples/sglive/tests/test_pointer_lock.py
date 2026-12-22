"""Pointer overlay acknowledgments and safe desktop input."""

import asyncio
import io
import json
import sys
from unittest.mock import AsyncMock, Mock

import pytest
from gateway import bar, server
from gateway.bar import BarProcess
from gateway.server import Gateway
from playwright.async_api import Error as PlaywrightError

if sys.platform == "darwin":
    from gateway import macos


def pointer_process() -> BarProcess:
    process = Mock(stdin=io.BytesIO(), stdout=io.BytesIO())
    result = BarProcess(process, control_loop=asyncio.get_running_loop())
    result.send = Mock()
    return result


def test_pointer_lock_waits_for_matching_ack() -> None:
    async def run() -> None:
        panel = pointer_process()
        try:
            request = asyncio.create_task(panel.lock_pointer(desktop_point=(12, 34)))
            await asyncio.sleep(0)
            lock = panel.send.call_args.args[0]
            assert lock["type"] == "pointer_lock"
            assert lock["desktop_point"] == (12, 34)
            panel.receive(
                json.dumps({"type": "bar_ack", "id": lock["id"] + 1}).encode()
            )
            await asyncio.sleep(0)
            assert not request.done()
            panel.receive(json.dumps({"type": "bar_ack", "id": lock["id"]}).encode())
            assert await request == lock["id"]
            panel.unlock_pointer(lock["id"])
            panel.send.assert_called_with({"type": "pointer_unlock", "id": lock["id"]})
        finally:
            panel.close()

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True])
def test_unfinished_lock_releases_matching_id(
    monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    monkeypatch.setattr(bar, "POINTER_ACK_SECONDS", 0.01 if not cancel else 1.5)

    async def run() -> None:
        panel = pointer_process()
        try:
            request = asyncio.create_task(panel.lock_pointer())
            await asyncio.sleep(0)
            if cancel:
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
            else:
                with pytest.raises(TimeoutError):
                    await request
            assert [call.args[0] for call in panel.send.call_args_list] == [
                {"type": "pointer_lock", "id": 1},
                {"type": "pointer_unlock", "id": 1},
            ]
            assert not panel.pending_acks
        finally:
            panel.close()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pointer gate")
@pytest.mark.parametrize("kind, click_count", [("click", 1), ("double_click", 2)])
def test_click_feedback_follows_ack_and_actual_dispatch(
    monkeypatch: pytest.MonkeyPatch, kind: str, click_count: int
) -> None:
    async def run() -> None:
        order = []
        page = macos.DesktopPage.__new__(macos.DesktopPage)
        page.monitor = Mock(generation=1)
        page.pointer_bar = Mock(lock_pointer=AsyncMock(return_value=7))
        page.pointer_bar.lock_pointer.side_effect = (
            lambda **kwargs: order.append("locked") or 7
        )
        page.pointer_bar.unlock_pointer.side_effect = lambda _: order.append("unlocked")
        page.pointer_bar.send.side_effect = lambda _: order.append("feedback")
        page.check = Mock(side_effect=lambda _: order.append("checked"))
        page.focus = Mock(return_value=9)
        page.hit = Mock(return_value=(10, "Search"))
        target = Mock(generation=1, point=Mock(return_value=(50, 60)))
        click = Mock(side_effect=lambda *args: order.append("clicked"))
        monkeypatch.setattr(macos, "click", click)
        action = {"action": kind, "x": 500, "y": 600}
        assert await page.act(target, action) == {"execution_method": "pointer"}
        assert order == [
            "checked",
            "locked",
            "checked",
            "clicked",
            "feedback",
            "unlocked",
        ]
        page.pointer_bar.lock_pointer.assert_awaited_once_with(desktop_point=(50, 60))
        page.pointer_bar.send.assert_called_once_with(
            {
                "type": "pointer_clicked",
                "id": 7,
                "desktop_point": (50, 60),
                "execution_method": "pointer",
                "click_count": click_count,
            }
        )
        click.assert_called_once_with(50, 60, kind == "double_click")

        order.clear()
        page.pointer_bar.lock_pointer.side_effect = TimeoutError()
        with pytest.raises(PlaywrightError, match="pointer control"):
            await page.act(target, action)
        assert order == ["checked"]

        order.clear()
        page.pointer_bar.lock_pointer.side_effect = None
        page.check.side_effect = [None, PlaywrightError("Window changed")]
        with pytest.raises(PlaywrightError, match="Window changed"):
            await page.act(target, action)
        assert order == ["unlocked"]

        order.clear()
        page.check.side_effect = None
        page.focus.side_effect = [9, 11]
        with pytest.raises(PlaywrightError, match="Focused control"):
            await page.act(target, action)
        assert order == ["unlocked"]
        assert click.call_count == 1
        page.pointer_bar.send.assert_called_once()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pointer gate")
@pytest.mark.parametrize("pointer_moved", [False, True])
def test_scroll_rechecks_actual_pointer_after_ack(
    monkeypatch: pytest.MonkeyPatch, pointer_moved: bool
) -> None:
    async def run() -> None:
        page = macos.DesktopPage.__new__(macos.DesktopPage)
        page.pointer_bar = Mock(lock_pointer=AsyncMock(return_value=7))
        page.check = Mock()
        page.focus = Mock(return_value=9)
        page.hit = Mock(return_value=None)
        point = (60, 40)
        actual_point = (61, 40) if pointer_moved else point
        page.pointer_position = Mock(side_effect=[point, actual_point])
        scroll = Mock()
        monkeypatch.setattr(macos, "scroll", scroll)
        action = {"action": "scroll", "dy": 50}
        target = Mock()
        if pointer_moved:
            with pytest.raises(PlaywrightError, match="Pointer moved"):
                await page.act(target, action)
            scroll.assert_not_called()
        else:
            assert await page.act(target, action) == {
                "execution_method": "pointer",
                "desktop_point": point,
            }
            scroll.assert_called_once_with(50)
        page.pointer_bar.lock_pointer.assert_awaited_once_with(desktop_point=point)
        page.pointer_bar.unlock_pointer.assert_called_once_with(7)
        page.pointer_bar.send.assert_not_called()

    asyncio.run(run())


def test_dead_pointer_process_is_closed_before_removing_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server, "MACOS", True)
    monkeypatch.setattr(server, "DESKTOP", True)

    async def run() -> None:
        gateway = Gateway()
        socket = AsyncMock()
        gateway.clients.add(socket)
        failed_bar = Mock(is_open=True, process=Mock(poll=Mock(return_value=1)))
        gateway.bar = failed_bar
        page = Mock(pointer_bar=failed_bar, hidden_process_id=123)
        gateway.tabs = Mock(page=page)
        # The old gate must remain installed until the child is actually gone.
        failed_bar.close.side_effect = lambda: (
            pytest.fail("Pointer gate was removed too soon")
            if page.pointer_bar is not failed_bar
            else None
        )
        try:
            await gateway.broadcast({"type": "frame"})
            await gateway.broadcast({"type": "frame"})
            assert [
                json.loads(call.args[0]) for call in socket.send_text.await_args_list
            ] == [
                {"type": "frame"},
                {"type": "frame"},
            ]
            assert page.pointer_bar is None and page.hidden_process_id is None
            assert gateway.bar is None
            failed_bar.close.assert_called_once()
        finally:
            await gateway.http.aclose()

    asyncio.run(run())
