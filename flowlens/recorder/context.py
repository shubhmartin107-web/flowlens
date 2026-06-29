from __future__ import annotations

from typing import Optional


class SpanContext:
    def __init__(self) -> None:
        self._stack: list[str] = []
        self._span_names: dict[str, str] = {}

    @property
    def current_span_id(self) -> Optional[str]:
        return self._stack[-1] if self._stack else None

    @property
    def depth(self) -> int:
        return len(self._stack)

    def push(self, span_id: str, name: str = "") -> None:
        self._stack.append(span_id)
        self._span_names[span_id] = name

    def pop(self) -> Optional[str]:
        if self._stack:
            sid = self._stack.pop()
            self._span_names.pop(sid, None)
            return sid
        return None

    def get_span_stack(self) -> list[str]:
        return list(self._stack)

    def is_empty(self) -> bool:
        return len(self._stack) == 0

    def clear(self) -> None:
        self._stack.clear()
        self._span_names.clear()
