"""Supervised AsyncMonty 1.7.0 Code-Mode Sandbox Pool with 2-Strike Local-Model Downgrade."""
from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pydantic_monty as pm


@dataclass(slots=True)
class MontyExecutionResult:
    ok: bool
    result: Any = None
    error: str | None = None
    downgraded_to_json_tools: bool = False


@dataclass(slots=True)
class MontySandboxPool:
    """Manages pydantic-monty AsyncMonty worker pool with strict resource limits & 2-strike fallback."""

    min_processes: int = 1
    max_processes: int = 2
    max_duration_secs: float = 4.0
    max_memory_bytes: int = 64 * 1024 * 1024
    _pool: pm.AsyncMonty | None = field(default=None, init=False, repr=False)
    _failure_strikes: dict[str, int] = field(default_factory=dict, init=False)

    async def _ensure_pool(self) -> pm.AsyncMonty:
        if self._pool is None:
            clock = "wall" if sys.platform == "win32" else "cpu"
            pool = pm.AsyncMonty(
                min_processes=self.min_processes,
                max_processes=self.max_processes,
                execution_clock=clock,
                request_timeout=self.max_duration_secs + 1.0,
            )
            await pool.__aenter__()
            self._pool = pool
        return self._pool

    def is_downgraded(self, agent_session_id: str) -> bool:
        return self._failure_strikes.get(agent_session_id, 0) >= 2

    def reset_strikes(self, agent_session_id: str) -> None:
        self._failure_strikes.pop(agent_session_id, None)

    async def run_batch(
        self,
        code: str,
        *,
        inputs: dict[str, Any] | None = None,
        external_lookup: dict[str, Callable[..., Any]] | None = None,
        agent_session_id: str = "default",
    ) -> MontyExecutionResult:
        if self.is_downgraded(agent_session_id):
            return MontyExecutionResult(
                ok=False,
                error="MONTY_2STRIKE_DOWNGRADE: use direct JSON tools for this session.",
                downgraded_to_json_tools=True,
            )

        pool = await self._ensure_pool()
        limits = pm.ResourceLimits(
            max_feed_duration_secs=self.max_duration_secs,
            max_turn_duration_secs=self.max_duration_secs,
            max_memory=self.max_memory_bytes,
            max_recursion_depth=64,
        )
        try:
            async with pool.checkout(limits=limits) as session:
                out = await asyncio.wait_for(
                    session.feed_run(
                        code,
                        inputs=inputs or {},
                        external_lookup=external_lookup or {},
                    ),
                    timeout=self.max_duration_secs + 1.5,
                )
            self._failure_strikes[agent_session_id] = 0
            return MontyExecutionResult(ok=True, result=out)
        except (TimeoutError, pm.MontyError, RuntimeError, OSError) as exc:
            strikes = self._failure_strikes.get(agent_session_id, 0) + 1
            self._failure_strikes[agent_session_id] = strikes
            return MontyExecutionResult(
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                downgraded_to_json_tools=strikes >= 2,
            )

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.__aexit__(None, None, None)
            self._pool = None
