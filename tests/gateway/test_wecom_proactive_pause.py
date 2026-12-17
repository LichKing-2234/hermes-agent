"""Exercise the actual home-notice and WeCom delivery routes without a live bot."""

import json
import logging
from unittest.mock import AsyncMock

import pytest

from gateway.config import HomeChannel, Platform, PlatformConfig
from plugins.platforms.wecom.adapter import WeComAdapter
from tests.gateway.restart_test_helpers import make_restart_runner


def _bot(bot_id="bot-one"):
    cfg = PlatformConfig(
        enabled=True,
        home_channel=HomeChannel(platform=Platform.WECOM, chat_id="room", name="Ops"),
        extra={"bot_id": bot_id, "group_policy": "allowlist", "group_allow_from": ["room", "other"]},
    )
    adapter = WeComAdapter(cfg)
    adapter._ws = AsyncMock(closed=False)
    adapter._text_batch_delay_seconds = 0
    adapter.handle_message = AsyncMock()
    adapter._request = AsyncMock(return_value={"errcode": 0})
    return adapter


def _runner(adapter):
    runner, _ = make_restart_runner(adapter)
    runner.config.platforms = {Platform.WECOM: adapter.config}
    runner.adapters = {Platform.WECOM: adapter}
    return runner


def _startup(adapter):
    return _runner(adapter)._send_home_channel_startup_notifications()


async def _inbound(adapter, room, key, text="hello", **body):
    await adapter._dispatch_payload({
        "cmd": "aibot_msg_callback",
        "headers": {"req_id": "request-" + key},
        "body": {
            "chattype": "group", "chatid": room, "msgid": "message-" + key,
            "from": {"userid": "user"}, "msgtype": "text", "text": {"content": text},
            **body,
        },
    })


@pytest.mark.asyncio
async def test_forbidden_home_stays_undelivered_across_restart_until_valid_activity(caplog):
    original = _bot()
    try:
        original._request.return_value = {"errcode": 93001, "errmsg": "not allow send msg in room"}
        assert not await _startup(original)
        assert original._request.await_count == 1
        assert not await _startup(original)
        assert original._request.await_count == 1
    finally:
        await original.disconnect()

    restored = _bot()
    try:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert not await _startup(restored)
        assert "Home-channel startup notification failed" not in caplog.text
        restored._request.assert_not_awaited()
        assert (await restored.send("other", "unrelated")).success
        assert restored._request.await_count == 1
        restored._request.reset_mock()
        await _inbound(restored, "other", "other")
        await _inbound(restored, "room", "empty", text="")
        restored._group_allow_from = ["other"]
        await _inbound(restored, "room", "blocked")
        restored._group_allow_from = ["room", "other"]
        await _inbound(restored, "room", "blocked")  # Duplicate redelivery.
        result = await restored.send("room", "still paused")
        assert not result.success and result.error_kind == "forbidden"
        restored._request.assert_not_awaited()

        await _inbound(restored, "room", "fresh")
        assert await _startup(restored)
        assert restored._request.await_count == 1
        assert restored._request.await_args.args[:2] == ("aibot_respond_msg", "request-fresh")
    finally:
        await restored.disconnect()

    next_boot = _bot()
    try:
        assert await _startup(next_boot)
        assert next_boot._request.await_args.args[0] == "aibot_send_msg"
    finally:
        await next_boot.disconnect()


@pytest.mark.asyncio
async def test_only_proactive_room_denial_pauses_and_scopes_to_bot():
    first, second = _bot(), _bot("bot-two")
    try:
        first._request.side_effect = [{"errcode": 846607}, {"errcode": 93001}, {"errcode": 0}]
        assert not (await first.send("room", "rate limited")).success
        denied = await first.send("room", "refused")
        assert not denied.success and denied.error_kind == "forbidden"
        assert first._request.await_count == 2
        assert not (await first.send("room", "paused")).success
        assert first._request.await_count == 2
        assert (await second.send("room", "different bot")).success
        first._reply_req_ids["prior"] = "original-request"
        assert (await first.send("room", "explicit reply", reply_to="prior")).success
        assert first._request.await_args.args[:2] == ("aibot_respond_msg", "original-request")
        assert not (await first.send("room", "still paused")).success
    finally:
        await first.disconnect()
        await second.disconnect()


@pytest.mark.asyncio
async def test_paused_room_keeps_restart_owed_and_prune_unsnoozed(tmp_path, monkeypatch, caplog):
    from gateway.run_housekeeping_disk import _post
    from hermes_cli.prune_advisor import Advice, DiskSnapshot

    adapter = _bot()
    runner = _runner(adapter)
    pending = tmp_path / "restart.json"
    pending.write_text('{"delivered_targets": []}')
    monkeypatch.setattr("gateway.run._planned_restart_notification_path", lambda: pending)
    advice = Advice(DiskSnapshot(2000, 100, 3000), 30, 3, 4, 1500)
    try:
        adapter._request.return_value = {"errcode": 93001}
        assert not await _post(runner, None, tmp_path, advice)
        assert adapter._request.await_count == 1
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert not await _post(runner, None, tmp_path, advice)
            await runner._replay_pending_planned_restart_notification()
        assert "Auto-prune prompt failed" not in caplog.text
        assert "Home-channel startup notification failed" not in caplog.text
        assert json.loads(pending.read_text())["delivered_targets"] == []
        assert adapter._request.await_count == 1

        adapter._request.return_value = {"errcode": 0}
        await _inbound(adapter, "room", "return")
        assert adapter._request.await_count == 1  # no backlog sent on the callback
        assert await _post(runner, None, tmp_path, advice)
        await runner._replay_pending_planned_restart_notification()
        assert not pending.exists()
        assert adapter._request.await_count == 3
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_media_refusal_pauses_before_next_upload_fallback_or_standalone_connection(tmp_path, monkeypatch):
    from plugins.platforms.wecom import adapter as wecom

    adapter = _bot()
    document = tmp_path / "note.txt"
    document.write_text("example")
    adapter._upload_media_bytes = AsyncMock(return_value={"media_id": "example"})
    adapter._request.return_value = {"errcode": 93001}
    try:
        refused = await adapter.send_document("room", str(document))
        assert not refused.success and refused.error_kind == "forbidden"
        adapter._prepare_outbound_media = AsyncMock()
        result = await adapter.send_image("room", "https://example.invalid/photo.png")
        assert not result.success and result.error_kind == "forbidden"
        adapter._prepare_outbound_media.assert_not_awaited()
        assert adapter._request.await_count == 1
        assert adapter._upload_media_bytes.await_count == 1

        monkeypatch.setattr("tools.send_message_senders._live_adapter", lambda *args: (None, None))
        monkeypatch.setattr(wecom, "check_wecom_requirements", lambda: True)
        connect = AsyncMock(return_value=False)
        monkeypatch.setattr(WeComAdapter, "connect", connect)
        outcome = await wecom._standalone_send(adapter.config, "room", "scheduled")
        assert "paused" in outcome["error"]
        connect.assert_not_awaited()
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_new_room_callback_wins_over_older_in_flight_refusal():
    adapter = _bot()

    async def refuse_late(*args):
        await _inbound(adapter, "room", "newer")
        return {"errcode": 93001}

    try:
        adapter._request.side_effect = refuse_late
        assert not (await adapter.send("room", "earlier")).success
        adapter._request.side_effect = None
        assert (await adapter.send("room", "after activity")).success
        assert adapter._request.await_args.args[:2] == ("aibot_respond_msg", "request-newer")
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_refusal_stops_retries_and_cannot_be_bypassed_by_a_blocked_callback(monkeypatch, tmp_path):
    adapter = _bot()
    adapter._request.return_value = {"errcode": 93001}
    try:
        adapter.send = AsyncMock(wraps=adapter.send)
        result = await adapter._send_with_retry("room", "retrying caller")
        assert not result.success and not result.retryable
        assert adapter.send.await_count == 1
        adapter._group_allow_from = ["other"]
        await _inbound(adapter, "room", "blocked")
        adapter._request.return_value = {"errcode": 0}
        assert not (await adapter.send("room", "blocked", reply_to="message-blocked")).success
        assert adapter._request.await_count == 1

        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "different-profile"))
        other = _bot()
        try:
            assert (await other.send("room", "same bot in another profile")).success
            assert not (await adapter.send("room", "original profile")).success
        finally:
            await other.disconnect()
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_volatile_pause_survives_storage_error_and_clears_on_valid_message(monkeypatch):
    from pathlib import Path

    adapter = _bot()

    def read_only(*args, **kwargs):
        raise PermissionError("read only")

    try:
        adapter._request.return_value = {"errcode": 93001}
        with monkeypatch.context() as patch:
            patch.setattr(Path, "touch", read_only)
            assert not (await adapter.send("room", "refused")).success
        adapter._request.return_value = {"errcode": 0}
        assert not (await adapter.send("room", "suspended")).success
        assert adapter._request.await_count == 1
        await _inbound(adapter, "room", "back")
        assert (await adapter.send("room", "eligible")).success
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_dm_and_expired_reply_do_not_reactivate_a_paused_group():
    adapter = _bot()
    try:
        adapter._request.return_value = {"errcode": 93001}
        assert not (await adapter.send("room", "refused")).success
        adapter._dm_policy = "open"
        await _inbound(adapter, "room", "private", chattype="single")
        await _inbound(adapter, "room", "missing-sender", **{"from": {}})
        assert not (await adapter.send("room", "suspended")).success
        assert adapter._request.await_count == 1

        adapter._reply_req_ids["prior"] = "request-prior"
        adapter._request.return_value = {"errcode": 846604}
        failed = await adapter.send("room", "expired", reply_to="prior")
        assert failed.error_kind == "forbidden"
        assert adapter._request.await_count == 2
        assert adapter._request.await_args.args[:2] == ("aibot_respond_msg", "request-prior")
    finally:
        await adapter.disconnect()
