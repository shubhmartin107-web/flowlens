from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class StorageConfig(BaseModel):
    backend: str = "sqlite"
    sqlite_path: str = str(Path.home() / ".flowlens" / "sessions.db")
    auto_export: bool = False
    export_dir: Optional[str] = None
    max_sessions: int = 1000


class DashboardConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 7860
    share: bool = False
    theme: str = "soft"
    page_size: int = 20


class AnalysisConfig(BaseModel):
    llm_provider: str = "none"
    llm_model: Optional[str] = None
    api_key: Optional[str] = Field(default=None)
    auto_analyze: bool = False
    anomaly_threshold: float = 2.0
    min_events_for_analysis: int = 5


class ApiConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    enabled: bool = True
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


class FlowLensConfig(BaseModel):
    storage: StorageConfig = Field(default_factory=StorageConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)

    @classmethod
    def from_env(cls) -> FlowLensConfig:
        storage = StorageConfig(
            sqlite_path=os.getenv("FLOWLENS_SQLITE_PATH", str(Path.home() / ".flowlens" / "sessions.db")),
            backend=os.getenv("FLOWLENS_STORAGE_BACKEND", "sqlite"),
        )
        dashboard = DashboardConfig(
            host=os.getenv("FLOWLENS_DASHBOARD_HOST", "127.0.0.1"),
            port=int(os.getenv("FLOWLENS_DASHBOARD_PORT", "7860")),
            share=os.getenv("FLOWLENS_DASHBOARD_SHARE", "").lower() in ("1", "true", "yes"),
        )
        analysis = AnalysisConfig(
            llm_provider=os.getenv("FLOWLENS_LLM_PROVIDER", "none"),
            llm_model=os.getenv("FLOWLENS_LLM_MODEL"),
            api_key=os.getenv("FLOWLENS_LLM_API_KEY"),
            auto_analyze=os.getenv("FLOWLENS_AUTO_ANALYZE", "").lower() in ("1", "true", "yes"),
        )
        api = ApiConfig(
            host=os.getenv("FLOWLENS_API_HOST", "127.0.0.1"),
            port=int(os.getenv("FLOWLENS_API_PORT", "8000")),
            enabled=os.getenv("FLOWLENS_API_ENABLED", "true").lower() in ("1", "true", "yes"),
        )
        return FlowLensConfig(
            storage=storage,
            dashboard=dashboard,
            analysis=analysis,
            api=api,
        )
