"""Desktop panel command messages and click-through safety."""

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


def controller(command: Mock) -> BarProcess:
    process = Mock(stdin=io.BytesIO(), stdout=io.BytesIO())
    result = BarProcess(
        process, control_loop=asyncio.get_running_loop(), command=command
    )
    result.send = Mock()
    return result


def test_bar_control_commands_and_matching_pointer_ack() -> None:
    async def run() -> None:
        command = Mock()
        panel = controller(command)
        try:
            panel.receive(b'{"type":"bar_command","command":"toggle_mic"}')
            panel.receive(b'{"type":"bar_command","command":"something_else"}')
            panel.receive(b"not json")
            await asyncio.sleep(0)
            command.assert_called_once_with("toggle_mic")
            request = asyncio.create_task(panel.lock_pointer())
            await asyncio.sleep(0)
            lock = panel.send.call_args.args[0]
            assert lock["type"] == "pointer_lock"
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
        panel = controller(Mock())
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


def test_native_mic_reports_browser_state_and_end_closes_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server, "DESKTOP", True)

    async def run() -> None:
        gateway = Gateway()
        socket = AsyncMock()
        gateway.clients.add(socket)
        gateway.desktop_connected = True
        gateway.stop = AsyncMock()
        try:
            await gateway.handle_bar_command("toggle_mic")
            assert gateway.mic_pending and not gateway.mic_active
            assert [
                json.loads(call.args[0]) for call in socket.send_text.await_args_list
            ] == [
                {"type": "mic_state", "active": False, "pending": True},
                {"type": "mic_control", "active": True},
            ]
            await gateway.receive_mic_state({"active": True, "pending": False})
            assert gateway.mic_active and not gateway.mic_pending
            await gateway.handle_bar_command("toggle_mic")
            assert json.loads(socket.send_text.await_args.args[0]) == {
                "type": "mic_control",
                "active": False,
            }
            await gateway.receive_mic_state({"active": False})
            assert not gateway.mic_active and not gateway.mic_pending
            await gateway.handle_bar_command("stop")
            gateway.stop.assert_awaited_once_with("bar")
            await gateway.handle_bar_command("end")
            socket.close.assert_awaited_once_with(code=1000)
            assert gateway.desktop_ending
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_muting_discards_partial_voice_without_canceling_active_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server, "DESKTOP", True)

    async def run() -> None:
        gateway = Gateway()
        gateway.broadcast = AsyncMock()
        final = asyncio.Event()
        pending = asyncio.create_task(final.wait())
        active = asyncio.create_task(asyncio.Event().wait())
        gateway.speech = [b"partial"]
        gateway.preroll.append(b"earlier")
        gateway.pending = pending
        gateway.utterance_final = final
        gateway.task = active
        gateway.executor = Mock(may_act=asyncio.Event())
        try:
            await gateway.receive_mic_state({"active": False, "pending": False})
            assert pending.cancelled()
            assert not active.done()
            assert (
                gateway.pending is None and not gateway.speech and not gateway.preroll
            )
            assert gateway.executor.may_act.is_set()
            assert {"type": "speech_stopped"} in [
                call.args[0] for call in gateway.broadcast.await_args_list
            ]
        finally:
            active.cancel()
            await asyncio.gather(active, return_exceptions=True)
            await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pointer gate")
def test_pointer_waits_for_ack_and_rechecks_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        order = []
        page = macos.DesktopPage.__new__(macos.DesktopPage)
        page.monitor = Mock(generation=1)
        page.pointer_bar = Mock(lock_pointer=AsyncMock(return_value=7))
        page.pointer_bar.lock_pointer.side_effect = lambda: order.append("locked") or 7
        page.pointer_bar.unlock_pointer.side_effect = lambda _: order.append("unlocked")
        page.check = Mock(side_effect=lambda _: order.append("checked"))
        page.focus = Mock(return_value=9)
        page.hit = Mock(return_value=(10, "Search"))
        target = Mock(generation=1, point=Mock(return_value=(50, 60)))
        click = Mock(side_effect=lambda *args: order.append("clicked"))
        monkeypatch.setattr(macos, "click", click)
        action = {"action": "click", "x": 500, "y": 600}
        await page.act(target, action)
        assert order == ["checked", "locked", "checked", "clicked", "unlocked"]
        page.pointer_bar.lock_pointer.assert_awaited_once_with()
        order.clear()
        page.pointer_bar.lock_pointer.side_effect = TimeoutError()
        with pytest.raises(PlaywrightError, match="pointer control"):
            await page.act(target, action)
        assert order == ["checked"]
        assert click.call_count == 1
        order.clear()
        page.pointer_bar.lock_pointer.side_effect = None
        page.check.side_effect = [None, PlaywrightError("Window changed")]
        with pytest.raises(PlaywrightError, match="Window changed"):
            await page.act(target, action)
        assert order == ["unlocked"]
        assert click.call_count == 1
        order.clear()
        page.check.side_effect = None
        page.focus.side_effect = [9, 11]
        with pytest.raises(PlaywrightError, match="Focused control"):
            await page.act(target, action)
        assert order == ["unlocked"]
        assert click.call_count == 1

    asyncio.run(run())


def test_child_exit_restores_web_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "DESKTOP", True)
    monkeypatch.setattr(server, "MACOS", True)

    async def run() -> None:
        gateway = Gateway()
        socket = AsyncMock()
        gateway.clients.add(socket)
        gateway.desktop_connected = True
        gateway.native_controls_active = True
        failed_bar = Mock(is_open=True, process=Mock(poll=Mock(return_value=1)))
        gateway.bar = failed_bar
        gateway.tabs = Mock(page=Mock(pointer_bar=failed_bar))
        try:
            await gateway.broadcast({"type": "frame"})
            await gateway.broadcast({"type": "frame"})
            events = [
                json.loads(call.args[0]) for call in socket.send_text.await_args_list
            ]
            assert events == [
                {"type": "session_state", "connected": True, "native_controls": False},
                {"type": "frame"},
                {"type": "frame"},
            ]
            assert not gateway.native_controls_active
            assert gateway.bar is None and gateway.tabs.page.pointer_bar is None
            failed_bar.close.assert_called_once()
        finally:
            await gateway.http.aclose()

    asyncio.run(run())
