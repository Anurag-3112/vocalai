"""Injectable clock protocol for deterministic time-based testing."""

import asyncio
import time
from datetime import UTC, datetime
from typing import Protocol


class Clock(Protocol):
    """Monotonic and UTC wall-clock abstraction."""

    def now(self) -> float:
        """Monotonic timestamp in seconds."""
        ...

    def utc_now(self) -> datetime:
        """Timezone-aware UTC datetime."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Async sleep for the specified duration."""
        ...


class SystemClock:
    """Default production clock backed by time.monotonic and asyncio.sleep."""

    def now(self) -> float:
        return time.monotonic()

    def utc_now(self) -> datetime:
        return datetime.now(UTC)

    async def sleep(self, seconds: float) -> None:
        if seconds > 0:
            await asyncio.sleep(seconds)


class FakeClock:
    """Deterministic virtual clock for testing rate limiters and circuit breakers."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start
        self._utc = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)

    def now(self) -> float:
        return self._now

    def utc_now(self) -> datetime:
        return self._utc

    def advance(self, seconds: float) -> None:
        self._now += max(0.0, seconds)

    async def sleep(self, seconds: float) -> None:
        self.advance(seconds)
        await asyncio.sleep(0)
