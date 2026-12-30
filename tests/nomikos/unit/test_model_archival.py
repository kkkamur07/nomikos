"""Unit tests for archiving V1 transcription models without deleting provenance."""

from __future__ import annotations

import asyncio
import importlib
import sys
import uuid
from collections.abc import Iterator
from types import ModuleType

import pytest
from sqlalchemy import Select
from sqlalchemy.dialects import postgresql

from backend.core.exceptions import ValidationError
from backend.ml.application.model_service import InferenceModelService
from backend.ml.infrastructure.model_repository import MlRepository
from backend.ml.infrastructure.orm_models import InferenceModel, InferenceTask
from tests.fixtures.paths import REPO_ROOT


class _FakeScalars:
    def __init__(self, rows: list) -> None:
        self._rows = rows

    def all(self) -> list:
        return list(self._rows)


class _FakeResult:
    def __init__(self, rows: list) -> None:
        self._rows = rows

    def scalars(self) -> _FakeScalars:
        return _FakeScalars(self._rows)

    def scalar_one_or_none(self) -> object | None:
        return self._rows[0] if self._rows else None


class _RecordingSession:
    def __init__(self, rows: list | None = None) -> None:
        self._rows = list(rows or [])
        self.statements: list = []
        self.committed = False

    async def __aenter__(self) -> _RecordingSession:
        return self

    async def __aexit__(self, *_: object) -> bool:
        return False

    async def execute(self, stmt: object) -> _FakeResult:
        self.statements.append(stmt)
        return _FakeResult(self._rows)

    async def commit(self) -> None:
        self.committed = True


@pytest.fixture(scope="module")
def seed_module() -> Iterator[ModuleType]:
    platform_scripts = REPO_ROOT / "scripts" / "platform"
    sys.path.insert(0, str(platform_scripts))
    try:
        yield importlib.import_module("seed_dev_inference")
    finally:
        sys.path.remove(str(platform_scripts))


def test_list_models_excludes_archived_by_default() -> None:
    repo = MlRepository()
    session = _RecordingSession()

    asyncio.run(repo.list_models(session))  # type: ignore[arg-type]

    assert len(session.statements) == 1
    stmt = session.statements[0]
    assert isinstance(stmt, Select)
    sql = str(stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
    assert "'archived'" in sql
    assert "IS DISTINCT FROM 'true'" in sql


def test_list_models_can_include_archived() -> None:
    repo = MlRepository()
    session = _RecordingSession()

    asyncio.run(repo.list_models(session, include_archived=True))  # type: ignore[arg-type]

    sql = str(session.statements[0].compile(dialect=postgresql.dialect()))
    assert "archived" not in sql


def test_require_model_for_task_rejects_archived_model() -> None:
    archived = InferenceModel(
        id=uuid.uuid4(),
        name="greek-v1",
        provider="calamari",
        task=InferenceTask.transcribe,
        artifact_ref="registry://greek-calamari-v1?tag=stable",
        default_params={"device": "cpu", "archived": True},
    )

    class _FakeRepo(MlRepository):
        async def get_model(self, session, model_id):  # type: ignore[override]
            return archived

    service = InferenceModelService(inference=_FakeRepo())
    with pytest.raises(ValidationError, match="archived"):
        asyncio.run(service.get_model_for_task(None, archived.id, InferenceTask.transcribe))  # type: ignore[arg-type]


def test_seed_deactivate_archived_models_marks_without_deleting(
    seed_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_greek = InferenceModel(
        name="greek-v1",
        provider="calamari",
        task=InferenceTask.transcribe,
        artifact_ref="registry://greek-calamari-v1?tag=stable",
        default_params={"device": "cpu"},
    )
    already_archived = InferenceModel(
        name="armenian-v1",
        provider="calamari",
        task=InferenceTask.transcribe,
        artifact_ref="registry://armenian-calamari-v1?tag=stable",
        default_params={"device": "cpu", "archived": True},
    )
    session = _RecordingSession([v1_greek, already_archived])
    monkeypatch.setattr(seed_module, "system_session", lambda: session)

    deactivated = asyncio.run(seed_module._deactivate_archived_models())

    assert deactivated == ["greek-v1"]
    assert v1_greek.default_params == {"device": "cpu", "archived": True}
    assert already_archived.default_params == {"device": "cpu", "archived": True}
    assert session.committed is True


def test_seed_deactivate_archived_models_marks_experimental_syriac_models(
    seed_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp_west = InferenceModel(
        name="syriac-west-v2-experimental",
        provider="bibocr",
        task=InferenceTask.transcribe,
        artifact_ref="registry://west_syriac-bibocr-v2-experimental?tag=stable",
        default_params={"device": "cpu"},
    )
    exp_east = InferenceModel(
        name="syriac-east-v2-experimental",
        provider="bibocr",
        task=InferenceTask.transcribe,
        artifact_ref="registry://east_syriac-bibocr-v2-experimental?tag=stable",
        default_params={"device": "cpu"},
    )
    session = _RecordingSession([exp_west, exp_east])
    monkeypatch.setattr(seed_module, "system_session", lambda: session)

    deactivated = asyncio.run(seed_module._deactivate_archived_models())

    assert deactivated == ["syriac-west-v2-experimental", "syriac-east-v2-experimental"]
    assert exp_west.default_params == {"device": "cpu", "archived": True}
    assert exp_east.default_params == {"device": "cpu", "archived": True}
    assert session.committed is True
