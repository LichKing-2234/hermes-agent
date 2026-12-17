"""WeCom has an absolute stream lifetime, including tool-only periods with no deltas."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from plugins.platforms.wecom.adapter import WeComAdapter


def _transport(*, keepalive=True, duration=0.08):
    adapter = WeComAdapter(PlatformConfig(enabled=True, extra={
        "stream_keepalive_enabled": keepalive,
        "stream_keepalive_interval_seconds": 0.02,
        "stream_safe_duration_seconds": duration,
    }))
    adapter._ws = AsyncMock(closed=False)
    adapter._remember_chat_req_id("room", "req-a")
    adapter._reply_req_ids["msg-a"] = "req-a"
    adapter._group_chat_ids.add("room")
    frames, closed = [], asyncio.Event()

    async def write(payload):
        frames.append(payload)
        req_id = payload["headers"]["req_id"]
        await adapter._dispatch_payload({"headers": {"req_id": req_id}, "errcode": 0})
        if payload["body"].get("stream", {}).get("finish"):
            closed.set()

    adapter._send_json = write
    return adapter, frames, closed


@pytest.mark.asyncio
@pytest.mark.parametrize("keepalive", [True, False])
async def test_silent_tool_turn_closes_early_then_delivers_once_on_original_request(keepalive):
    adapter, frames, closed = _transport(keepalive=keepalive)
    consumer = GatewayStreamConsumer(
        adapter, "room", StreamConsumerConfig(chat_type="group", cursor="", buffer_threshold=1),
        initial_reply_to_id="msg-a",
    )
    task = asyncio.create_task(consumer.run())
    try:
        await asyncio.wait_for(closed.wait(), timeout=3)
        seed, notice = [frame["body"]["stream"] for frame in frames]
        assert not seed["finish"] and notice["finish"] and seed["id"] == notice["id"]
        assert "处理中" in notice["content"]
        assert not consumer.final_content_delivered

        adapter._remember_chat_req_id("room", "req-b")
        adapter._reply_req_ids["msg-b"] = "req-b"
        assert await adapter.send_stream_frame("", chat_id="room", turn_id="other", reply_to="msg-b")
        assert await adapter.send_stream_frame("short", chat_id="room", turn_id="other", finalize=True)
        assert await adapter.send_stream_frame("partial", chat_id="room", turn_id=consumer._turn_id,
                                               reply_to="msg-a")
        final = "The completed answer belongs to the original request."
        consumer.on_delta(final)
        consumer.finish(final)
        await asyncio.wait_for(task, timeout=3)
        assert consumer.final_content_delivered
        assert [frame["body"] for frame in frames if frame["headers"]["req_id"] == "req-a"][2:] == [
            {"msgtype": "markdown", "markdown": {"content": final}},
        ]
        assert [frame["body"]["stream"]["content"] for frame in frames
                if frame["headers"]["req_id"] == "req-b"] == ["<think></think>", "short"]
        assert not adapter._stream_turns
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_heartbeat_does_not_move_deadline_or_reopen_sealed_stream():
    adapter, frames, closed = _transport()
    route = dict(chat_id="room", turn_id="a", reply_to="msg-a")
    try:
        assert await adapter.send_stream_frame("work in progress", **route)
        await asyncio.wait_for(closed.wait(), timeout=3)
        assert len([p for p in frames if p["body"]["stream"]["finish"]]) == 1
        assert "work in progress" not in frames[-1]["body"]["stream"]["content"]
        count = len(frames)
        assert await adapter.send_stream_frame("do not leak this preview", **route)
        assert len(frames) == count
        assert await adapter.send_stream_frame("answer", finalize=True, **route)
        assert [p["body"] for p in frames[count:]] == [{"msgtype": "markdown", "markdown": {"content": "answer"}}]
        assert not adapter._stream_turns
        assert not adapter._stream_expired_chats
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_late_notice_ack_and_consumer_cancellation_still_deliver_answer_once():
    adapter, frames, closed = _transport()
    write = adapter._send_json
    delivered = asyncio.Event()

    async def slow_notice(payload):
        if payload["body"].get("stream", {}).get("finish"):
            frames.append(payload)
            closed.set()  # Keep the control worker blocked on the notice ack.
            return
        await write(payload)
        if "markdown" in payload["body"]:
            delivered.set()

    adapter._send_json = slow_notice
    route = dict(chat_id="room", turn_id="first", reply_to="msg-a")
    try:
        assert await adapter.send_stream_frame("", **route)
        await asyncio.wait_for(closed.wait(), timeout=3)
        adapter._remember_chat_req_id("room", "req-b")
        adapter._reply_req_ids.clear()  # Emulate eviction during a long turn.
        pending = asyncio.create_task(adapter.send_stream_frame("answer", finalize=True, **route))
        await asyncio.sleep(0)  # Let the final reach the independent control worker.
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await adapter._dispatch_payload({"headers": {"req_id": "req-a"}, "errcode": 0})
        await asyncio.wait_for(delivered.wait(), timeout=3)
        assert [(p["headers"]["req_id"], p["body"]["markdown"]["content"])
                for p in frames if "markdown" in p["body"]] == [("req-a", "answer")]
        assert not adapter._stream_turns
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_notice_rejection_still_delivers_one_answer_in_order():
    adapter, frames, closed = _transport()
    write = adapter._send_json

    async def reject_notice(payload):
        if payload["body"].get("stream", {}).get("finish"):
            frames.append(payload)
            await adapter._dispatch_payload({"headers": payload["headers"], "errcode": 846608})
            closed.set()
        else:
            await write(payload)

    adapter._send_json = reject_notice
    route = dict(chat_id="room", turn_id="turn-a", reply_to="msg-a")
    try:
        assert await adapter.send_stream_frame("", **route)
        await asyncio.wait_for(closed.wait(), timeout=3)
        adapter._remember_chat_req_id("room", "req-b")
        answer = "a" * (adapter.MAX_MESSAGE_LENGTH + 70)
        assert await adapter.send_stream_frame(answer, finalize=True, **route)
        assert [p["headers"]["req_id"] for p in frames] == ["req-a"] * len(frames)
        chunks = [p["body"]["markdown"]["content"] for p in frames if "markdown" in p["body"]]
        assert len(chunks) >= 2
        assert sum(chunk.count("a") for chunk in chunks) == len(answer)
        assert not adapter._stream_turns
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_cancelled_consumer_never_promises_an_answer_after_stop():
    adapter, frames, closed = _transport()
    seeded = asyncio.Event()
    write = adapter._send_json

    async def mark_seeded(payload):
        await write(payload)
        seeded.set()

    adapter._send_json = mark_seeded
    consumer = GatewayStreamConsumer(adapter, "room", StreamConsumerConfig(chat_type="group"),
                                     initial_reply_to_id="msg-a")
    task = asyncio.create_task(consumer.run())
    try:
        await asyncio.wait_for(seeded.wait(), timeout=3)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.wait_for(closed.wait(), timeout=3)
        assert not frames[-1]["body"]["stream"]["content"].strip()
        assert not adapter._stream_turns
    finally:
        await adapter.disconnect()
