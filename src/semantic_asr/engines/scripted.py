"""A deterministic engine for tests and the model-free demo.

It returns pre-written hypotheses, so it must never be mistaken for a real
model: its identity is unpinned and named ``scripted``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .base import (
    AudioWindow,
    EngineCapabilities,
    EngineIdentity,
    Hypothesis,
    TranscriptionPolicy,
    check_policy,
)

__all__ = ["ScriptedEngine"]

Script = Callable[[AudioWindow, TranscriptionPolicy], Sequence[Hypothesis | str]]


class ScriptedEngine:
    """Return the same hypotheses for every window, or whatever ``script`` returns.

    Plain strings become unscored hypotheses in the given order.
    """

    def __init__(
        self,
        responses: Sequence[Hypothesis | str] | Script = (),
        *,
        capabilities: EngineCapabilities | None = None,
        name: str = "scripted",
    ) -> None:
        self._script: Script = (
            responses
            if callable(responses)
            else (lambda window, policy, rows=tuple(responses): rows)
        )
        self.identity = EngineIdentity(engine=name, model="scripted", runtime="semantic-asr")
        self.capabilities = capabilities or EngineCapabilities(
            n_best=True,
            initial_prompt=True,
            hotwords=True,
            context_prompt=True,
            verbatim_control=True,
            languages=(),
        )
        self.calls: list[tuple[AudioWindow, TranscriptionPolicy]] = []

    def transcribe(self, window: AudioWindow, policy: TranscriptionPolicy) -> list[Hypothesis]:
        check_policy(self.capabilities, policy, engine=self.identity.engine)
        self.calls.append((window, policy))
        rows = []
        for index, item in enumerate(self._script(window, policy), 1):
            if isinstance(item, Hypothesis):
                rows.append(item)
            elif str(item).strip():
                rows.append(Hypothesis(text=str(item).strip(), rank=index))
        if not self.capabilities.n_best:
            rows = rows[:1]
        return rows
