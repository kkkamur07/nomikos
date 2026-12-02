"""A history snapshot undoes a bulk delete, a merge and a split completely (ADR 0014).

Ground truth, model text, the page-text pairing, and the line and region tags with
the inline spans (ADR 0015) all come back, not only the outlines, because the
editor's Undo after those edits is a snapshot restore. Its undo points are pruned
apart from the history panel's manual snapshots.
"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

import infrastructure.models  # noqa: F401 - register all ORM mappers
from backend.document.infrastructure.orm_models import (
    LineTranscription,
    Transcription,
    TranscriptionKind,
)
from infrastructure.db import sync_system_session
from tests.nomikos.integration.helpers import (  # noqa: F401
    documents_url,
    make_part,
    return_pooled_connections_before_leaving,
)


def _row(order: int) -> dict:
    top = order * 60
    return {
        "order": order,
        "kind": "polygon",
        "points": [[0, top], [100, top], [100, top + 40], [0, top + 40]],
        "source": "manual",
        "approved_text": f"truth {order}",
    }


def _texts(lines: list[dict]) -> list[tuple[str, list[tuple[str, str]]]]:
    return [
        (
            line["id"],
            sorted((row["transcription_kind"], row["text"]) for row in line["line_transcriptions"]),
        )
        for line in lines
    ]


def _tagged(lines: list[dict]) -> list[tuple[str, str | None, list | None]]:
    return [
        (
            line["id"],
            line["tag_id"],
            next(
                row["text_tags"]
                for row in line["line_transcriptions"]
                if row["transcription_kind"] == "ground_truth"
            ),
        )
        for line in lines
    ]


def _block_tags(client: TestClient, headers: dict[str, str], base: str) -> list:
    layout = client.get(f"{base}/layout", headers=headers)
    assert layout.status_code == 200, layout.text
    return [(block["id"], block["tag_id"]) for block in layout.json()["blocks"]]


def _tag(client: TestClient, headers: dict[str, str], project: dict, base: str, ids: list[str]):
    """Region and line tags on the page, and spans on the first two lines' truth."""
    listed = client.get(f"/projects/{project['id']}/tags", headers=headers)
    assert listed.status_code == 200, listed.text
    tags = {f"{tag['kind']}:{tag['key']}": tag["id"] for tag in listed.json()}
    block = client.post(
        f"{base}/blocks",
        headers=headers,
        json={"box": {"points": [[0, 0], [200, 0], [200, 400], [0, 400]]}},
    )
    assert block.status_code == 201, block.text
    tagged = client.put(
        f"{base}/blocks/{block.json()['id']}/tag",
        headers=headers,
        json={"tag_id": tags["structure:paragraph"]},
    )
    assert tagged.status_code == 200, tagged.text
    for line_id, key in zip(ids[:2], ("heading", "marginalia"), strict=True):
        tagged = client.put(
            f"{base}/lines/{line_id}/tag",
            headers=headers,
            json={"tag_id": tags[f"structure:{key}"]},
        )
        assert tagged.status_code == 200, tagged.text
    lines = client.get(f"{base}/lines", headers=headers).json()
    document_url = base.rsplit("/parts/", 1)[0]
    for line in lines[:2]:
        row = next(
            row
            for row in line["line_transcriptions"]
            if row["transcription_kind"] == "ground_truth"
        )
        spans = [
            # Pairing wrote the page text ("one", "two") as these lines' truth.
            {"tag_id": tags["text:person"], "offset": 0, "length": 2},
            {"tag_id": tags["text:place"], "offset": 1, "length": 2},
        ]
        saved = client.patch(
            f"{document_url}/transcriptions/{row['transcription_id']}/lines/{line['id']}",
            headers=headers,
            json={"text": row["text"], "text_tags": spans},
        )
        assert saved.status_code == 200, saved.text


def _width(line: dict) -> float:
    xs = [point[0] for point in line["points"]]
    return max(xs) - min(xs)


def _pairs(client: TestClient, headers: dict[str, str], base: str) -> list:
    pairing = client.get(f"{base}/pairing", headers=headers)
    assert pairing.status_code == 200, pairing.text
    return [text_line["paired_line_id"] for text_line in pairing.json()["text_lines"]]


def _page(client: TestClient, headers: dict[str, str], project: dict) -> tuple[str, list[str]]:
    document_id, part_id = make_part(client, headers, project, name="Restore page")
    base = f"{documents_url(project['id'])}/{document_id}/parts/{part_id}"
    replace = client.put(
        f"{base}/lines", headers=headers, json={"lines": [_row(index) for index in range(3)]}
    )
    assert replace.status_code == 200, replace.text
    ids = [line["id"] for line in replace.json()]
    with sync_system_session() as session:
        layer = Transcription(
            document_id=uuid.UUID(document_id), name="Model", kind=TranscriptionKind.model
        )
        session.add(layer)
        session.flush()
        for index, line_id in enumerate(ids):
            session.add(
                LineTranscription(
                    line_id=uuid.UUID(line_id),
                    transcription_id=layer.id,
                    text=f"model {index}",
                    confidence=0.5,
                    character_confidences=[0.5] * len(f"model {index}"),
                )
            )
        session.commit()
    imported = client.put(
        f"{base}/page-transcription", headers=headers, json={"text": "one\ntwo\nthree"}
    )
    assert imported.status_code == 200, imported.text
    for order, line_id in enumerate(ids[:2]):
        paired = client.post(
            f"{base}/pairings", headers=headers, json={"line_id": line_id, "text_line_order": order}
        )
        assert paired.status_code == 200, paired.text
    return base, ids


@pytest.mark.parametrize("edit", ["bulk_delete", "merge", "split"])
def test_a_snapshot_taken_before_the_edit_restores_text_and_pairing(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict, edit: str
) -> None:
    base, ids = _page(client, owner_headers, owner_project)
    _tag(client, owner_headers, owner_project, base, ids)
    before = client.get(f"{base}/lines", headers=owner_headers).json()
    blocks_before = _block_tags(client, owner_headers, base)
    assert all(tag_id for _, tag_id, spans in _tagged(before)[:2])
    pairs_before = _pairs(client, owner_headers, base)
    assert pairs_before[:2] == ids[:2]

    snapshot = client.post(f"{base}/history", headers=owner_headers)
    assert snapshot.status_code == 201, snapshot.text

    if edit == "bulk_delete":
        response = client.post(
            f"{base}/lines/bulk-delete", headers=owner_headers, json={"line_ids": ids[:2]}
        )
    elif edit == "merge":
        response = client.post(
            f"{base}/lines/merge", headers=owner_headers, json={"line_ids": ids[:2]}
        )
    else:
        response = client.post(
            f"{base}/lines/split",
            headers=owner_headers,
            json={"line_id": ids[0], "cut": {"kind": "text_offset", "offset": 1}},
        )
    assert response.status_code == 200, response.text
    assert _texts(response.json()) != _texts(before)
    assert _tagged(response.json()) != _tagged(before)

    restored = client.post(f"{base}/history/{snapshot.json()['id']}/restore", headers=owner_headers)

    assert restored.status_code == 200, restored.text
    assert _texts(restored.json()) == _texts(before)
    assert [line["points"] for line in restored.json()] == [line["points"] for line in before]
    assert _pairs(client, owner_headers, base) == pairs_before
    assert _tagged(restored.json()) == _tagged(before)
    assert _block_tags(client, owner_headers, base) == blocks_before
    model_rows = [
        row
        for line in restored.json()
        for row in line["line_transcriptions"]
        if row["transcription_kind"] == "model"
    ]
    assert all(row["confidence"] == pytest.approx(0.5) for row in model_rows)
    assert all(row["character_confidences"] for row in model_rows)


def test_undo_points_never_push_manual_snapshots_out(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    base, ids = _page(client, owner_headers, owner_project)
    manual = []
    for _ in range(5):
        created = client.post(f"{base}/history", headers=owner_headers)
        assert created.status_code == 201, created.text
        assert "purpose" not in created.json()["state"]
        manual.append(created.json()["id"])

    # Six edits the way the editor makes them: an undo point, then the write.
    for _ in range(6):
        point = client.post(f"{base}/history?purpose=undo", headers=owner_headers)
        assert point.status_code == 201, point.text
        assert point.json()["state"]["purpose"] == "undo"
        current = client.get(f"{base}/lines", headers=owner_headers).json()
        widest = max(current, key=lambda line: _width(line))
        xs = [point[0] for point in widest["points"]]
        middle = (min(xs) + max(xs)) / 2
        split = client.post(
            f"{base}/lines/split",
            headers=owner_headers,
            json={
                "line_id": widest["id"],
                "cut": {"kind": "line", "points": [[middle, 0], [middle, 1]]},
            },
        )
        assert split.status_code == 200, split.text

    listed = client.get(f"{base}/history", headers=owner_headers)
    assert listed.status_code == 200, listed.text
    assert sorted(item["id"] for item in listed.json()) == sorted(manual)
    undo_points = client.get(f"{base}/history?purpose=undo", headers=owner_headers).json()
    assert len(undo_points) == 5
    with sync_system_session() as session:
        rows = session.execute(
            text(
                "select count(*) from annotation_history_snapshots "
                "where part_id = :part_id and state->>'purpose' = 'undo'"
            ),
            {"part_id": base.rsplit("/", 1)[-1]},
        ).scalar_one()
    assert rows == 5
    for snapshot_id in manual:
        restored = client.post(f"{base}/history/{snapshot_id}/restore", headers=owner_headers)
        assert restored.status_code == 200, restored.text
        assert [line["id"] for line in restored.json()] == ids
