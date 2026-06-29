from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from flowlens.recorder import SessionRecorder


class FlowLensIntegration(ABC):
    @abstractmethod
    def instrument(self, recorder: SessionRecorder) -> Any:
        ...

    @abstractmethod
    def get_name(self) -> str:
        ...
