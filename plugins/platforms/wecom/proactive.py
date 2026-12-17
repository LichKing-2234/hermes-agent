"""WeCom rejects proactive delivery to an inactive room until it interacts again."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

ROOM_DENIED = 93001
PAUSED_MESSAGE = "WeCom push paused until the room sends the bot a new message"


class RoomPushPaused(RuntimeError):
    """Stop a proactive send, including a fallback from an expired reply."""


class RoomPushPauses:
    """Each marker belongs to one transport profile, bot and room, even across restarts."""

    def __init__(self, bot_id: str):
        self._root = get_hermes_home() / "plugin-data" / "wecom" / "paused"
        self._bot_id = bot_id
        self._volatile: set[Path] = set()

    def _marker(self, chat_id: str) -> Path:
        key = f"{self._bot_id}\0{chat_id}".encode()
        return self._root / hashlib.sha256(key).hexdigest()

    def paused(self, chat_id: str) -> bool:
        marker = self._marker(chat_id)
        try:
            return marker in self._volatile or marker.is_file()
        except OSError:
            return False

    def pause(self, chat_id: str) -> None:
        marker = self._marker(chat_id)
        try:
            self._root.mkdir(parents=True, exist_ok=True, mode=0o700)
            marker.touch(mode=0o600)
        except OSError as exc:
            self._volatile.add(marker)
            logger.warning("WeCom push pause is in memory only (%s)", type(exc).__name__)

    def resume(self, chat_id: str) -> None:
        marker = self._marker(chat_id)
        if not self.paused(chat_id):
            return
        self._volatile.discard(marker)
        try:
            marker.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not clear WeCom room push pause (%s)", type(exc).__name__)
            return
        logger.info("WeCom room activity restored proactive delivery")
