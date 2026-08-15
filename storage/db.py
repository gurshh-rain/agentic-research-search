"""SQLite storage for pipeline checkpointer and eval results."""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Generator

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from sqlmodel import Field, Session, SQLModel, create_engine

DB_PATH = os.getenv("DB_PATH", "sqlite:///research_verify.sqlite")


def _db_file_from_uri(conn_string: str) -> str:
    """Convert a SQLAlchemy-style SQLite URI into a filesystem path for sqlite3."""
    if conn_string == ":memory:" or conn_string == "sqlite:///:memory:":
        return ":memory:"
    if conn_string.startswith("sqlite:///"):
        return conn_string[10:]
    return conn_string


def get_saver() -> SqliteSaver:
    """LangGraph checkpointer backed by a persistent SQLite connection."""
    db_file = _db_file_from_uri(DB_PATH)
    conn = sqlite3.connect(db_file, check_same_thread=False)
    # Allow our Pydantic state models to be serialized/deserialized via msgpack.
    allowed = [
        ("pipeline.state", "SourceDoc"),
        ("pipeline.state", "AtomicClaim"),
        ("pipeline.state", "ClaimCluster"),
        ("pipeline.state", "PipelineState"),
    ]
    serde = JsonPlusSerializer(allowed_msgpack_modules=allowed)
    return SqliteSaver(conn, serde=serde)


class EvalResult(SQLModel, table=True):
    __tablename__ = "eval_results"
    id: int | None = Field(default=None, primary_key=True)
    case_id: str = Field(index=True)
    run_mode: str = Field(default="checker_only")
    precision: float
    recall: float
    f1: float
    baseline_precision: float
    baseline_recall: float
    baseline_f1: float
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    details: str = ""


_engine = create_engine(DB_PATH)


def create_tables() -> None:
    SQLModel.metadata.create_all(_engine)


@contextmanager
def get_session() -> Generator[Session, Any, None]:
    with Session(_engine) as session:
        yield session


def save_eval_result(result: EvalResult) -> None:
    create_tables()
    with Session(_engine) as session:
        session.add(result)
        session.commit()
