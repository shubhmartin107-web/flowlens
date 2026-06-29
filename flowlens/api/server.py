from __future__ import annotations

from typing import Optional

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from flowlens.api.routes import create_router
from flowlens.config import FlowLensConfig
from flowlens.storage.base import StorageBackend
from flowlens.storage.sqlite import SQLiteStorage


def create_app(
    config: Optional[FlowLensConfig] = None,
    storage: Optional[StorageBackend] = None,
) -> FastAPI:
    cfg = config or FlowLensConfig()
    app = FastAPI(
        title="FlowLens API",
        version="0.1.0",
        description="Observability and debugging API for agentic AI workflows",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    st = storage or SQLiteStorage(db_path=cfg.storage.sqlite_path)
    router = create_router(st)
    app.include_router(router)

    return app


def serve(config: Optional[FlowLensConfig] = None) -> None:
    cfg = config or FlowLensConfig()
    app = create_app(config)
    uvicorn.run(
        app,
        host=cfg.api.host,
        port=cfg.api.port,
        log_level="info",
    )
