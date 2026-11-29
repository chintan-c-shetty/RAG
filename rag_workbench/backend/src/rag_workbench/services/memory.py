"""Short-term conversation memory: the last few question/answer pairs.

Used only to understand follow-up questions ("and what about sick leave?").
It is a cache: Postgres (the messages table) stays the source of truth.

    get()  -> recent turns, or None when the cache has nothing (expired,
              restarted, or a conversation reopened later)
    The caller then reloads the turns from Postgres and calls set().

Redis keeps one list per conversation, trimmed to `max_turns` and expiring
after `ttl_seconds` without use. Another backend (in-process, Memcached, ...)
only needs to implement BaseConversationMemory.
"""

import asyncio
import json
import uuid
import weakref
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass

from ..config import settings

# Long answers are shortened in memory; the rewrite only needs the gist.
_MAX_ANSWER_CHARS = 1500


@dataclass
class Turn:
    question: str
    answer: str


class BaseConversationMemory(ABC):
    @abstractmethod
    async def get(self, conversation_id: uuid.UUID) -> list[Turn] | None:
        """Recent turns, oldest first; None if nothing is cached."""

    @abstractmethod
    async def set(self, conversation_id: uuid.UUID, turns: list[Turn]) -> None:
        """Replace the cached turns (after reloading them from Postgres)."""

    @abstractmethod
    async def append(self, conversation_id: uuid.UUID, turn: Turn) -> None:
        """Add the newest turn."""

    @abstractmethod
    async def clear(self, conversation_id: uuid.UUID) -> None:
        """Forget a conversation (e.g. when it is deleted)."""


class RedisConversationMemory(BaseConversationMemory):
    def __init__(self, url: str, max_turns: int, ttl_seconds: int):
        import redis.asyncio as redis

        self.redis = redis.from_url(url, decode_responses=True, socket_connect_timeout=2, socket_timeout=2)
        self.max_turns = max_turns
        self.ttl = ttl_seconds

    @staticmethod
    def _key(conversation_id: uuid.UUID) -> str:
        return f"rag:conversation:{conversation_id}:turns"

    @staticmethod
    def _dump(turn: Turn) -> str:
        return json.dumps(asdict(Turn(turn.question, turn.answer[:_MAX_ANSWER_CHARS])))

    async def get(self, conversation_id):
        key = self._key(conversation_id)
        # A cached empty conversation is stored as one "[]" marker, so that
        # "nothing cached" (None) and "no turns yet" ([]) stay different.
        raw = await self.redis.lrange(key, 0, -1)
        if not raw:
            return None
        await self.redis.expire(key, self.ttl)
        return [Turn(**json.loads(item)) for item in raw if item != "[]"]

    async def set(self, conversation_id, turns):
        key = self._key(conversation_id)
        items = [self._dump(t) for t in turns[-self.max_turns:]] or ["[]"]
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.delete(key).rpush(key, *items).expire(key, self.ttl)
            await pipe.execute()

    async def append(self, conversation_id, turn):
        key = self._key(conversation_id)
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.lrem(key, 0, "[]").rpush(key, self._dump(turn)).ltrim(key, -self.max_turns, -1).expire(key, self.ttl)
            await pipe.execute()

    async def clear(self, conversation_id):
        await self.redis.delete(self._key(conversation_id))

    async def ping(self) -> None:
        await self.redis.ping()


_instances: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, RedisConversationMemory]" = weakref.WeakKeyDictionary()


def get_memory() -> RedisConversationMemory:
    """One client per event loop (async Redis connections can't cross loops)."""
    loop = asyncio.get_running_loop()
    memory = _instances.get(loop)
    if memory is None:
        memory = _instances[loop] = RedisConversationMemory(
            settings.redis_url, settings.chat_history_turns, settings.chat_cache_ttl_seconds
        )
    return memory
