"""Inline spans and line tags through a split, a merge and a bulk delete (ADR 0014, 0015)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.nomikos.integration.helpers import (  # noqa: F401
    documents_url,
    make_part,
    return_pooled_connections_before_leaving,
)

pytestmark = pytest.mark.integration


def _row(order: int, text: str | None) -> dict:
    top = order * 60
    row: dict = {
        "order": order,
        "kind": "polygon",
        "points": [[0, top], [100, top], [100, top + 40], [0, top + 40]],
        "source": "manual",
    }
    if text is not None:
        row["approved_text"] = text
    return row


def _tags(client: TestClient, headers: dict[str, str], project_id: str) -> dict[str, str]:
    response = client.get(f"/projects/{project_id}/tags", headers=headers)
    assert response.status_code == 200, response.text
    return {f"{tag['kind']}:{tag['key']}": tag["id"] for tag in response.json()}


class Page:
    def __init__(
        self,
        client: TestClient,
        headers: dict[str, str],
        project: dict,
        texts: tuple[str | None, ...],
    ) -> None:
        self.client, self.headers = client, headers
        self.document_id, part_id = make_part(client, headers, project, name="Tagged edits")
        self.base = f"{documents_url(project['id'])}/{self.document_id}/parts/{part_id}"
        replace = client.put(
            f"{self.base}/lines",
            headers=headers,
            json={"lines": [_row(index, text) for index, text in enumerate(texts)]},
        )
        assert replace.status_code == 200, replace.text
        self.ids = [line["id"] for line in replace.json()]
        self.tags = _tags(client, headers, project["id"])
        self.project_id = project["id"]

    def lines(self) -> list[dict]:
        response = self.client.get(f"{self.base}/lines", headers=self.headers)
        assert response.status_code == 200, response.text
        return response.json()

    def tag_line(self, line_id: str, key: str | None) -> None:
        response = self.client.put(
            f"{self.base}/lines/{line_id}/tag",
            headers=self.headers,
            json={"tag_id": self.tags[f"structure:{key}"] if key else None},
        )
        assert response.status_code == 200, response.text

    def span(self, key: str, offset: int, length: int) -> dict:
        return {"tag_id": self.tags[f"text:{key}"], "offset": offset, "length": length}

    def set_spans(self, line_id: str, spans: list[dict]) -> None:
        line = next(line for line in self.lines() if line["id"] == line_id)
        row = _truth_row(line)
        url = (
            f"{documents_url(self.project_id)}/{self.document_id}/transcriptions/"
            f"{row['transcription_id']}/lines/{line_id}"
        )
        response = self.client.patch(
            url, headers=self.headers, json={"text": row["text"], "text_tags": spans}
        )
        assert response.status_code == 200, response.text

    def post(self, path: str, body: dict) -> list[dict]:
        response = self.client.post(f"{self.base}/{path}", headers=self.headers, json=body)
        assert response.status_code == 200, response.text
        return response.json()


def _truth_row(line: dict) -> dict:
    return next(
        row for row in line["line_transcriptions"] if row["transcription_kind"] == "ground_truth"
    )


def _truth(line: dict) -> tuple[str, list[dict]] | None:
    rows = [r for r in line["line_transcriptions"] if r["transcription_kind"] == "ground_truth"]
    return (rows[0]["text"], rows[0]["text_tags"] or []) if rows else None


def test_a_caret_split_partitions_spans_and_the_new_piece_keeps_the_line_tag(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    page = Page(client, owner_headers, owner_project, ("alpha beta gamma", "next"))
    page.tag_line(page.ids[0], "heading")
    left = page.span("person", 0, 5)  # "alpha"
    across = page.span("place", 6, 7)  # "beta ga"
    right = page.span("date", 11, 5)  # "gamma"
    page.set_spans(page.ids[0], [left, across, right])

    lines = page.post(
        "lines/split", {"line_id": page.ids[0], "cut": {"kind": "text_offset", "offset": 10}}
    )

    first, fresh = lines[0], lines[1]
    assert first["id"] == page.ids[0]
    assert _truth(first) == ("alpha beta", [left, {**across, "length": 4}])
    # The space after the cut is trimmed, so the right piece starts at 11.
    second_text, second_spans = _truth(fresh)  # type: ignore[misc]
    assert second_text == "gamma"
    assert sorted(second_spans, key=lambda s: (s["offset"], s["length"])) == [
        {**across, "offset": 0, "length": 2},
        {**right, "offset": 0},
    ]
    assert first["tag_id"] == fresh["tag_id"] == page.tags["structure:heading"]
    assert lines[2]["tag_id"] is None


def test_a_caret_split_with_unsaved_text_moves_spans_onto_it_first(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    page = Page(client, owner_headers, owner_project, ("alpha beta",))
    beta = page.span("place", 6, 4)
    page.set_spans(page.ids[0], [beta])

    lines = page.post(
        "lines/split",
        {
            "line_id": page.ids[0],
            "cut": {"kind": "text_offset", "offset": 3, "text": "XX alpha beta"},
        },
    )

    assert _truth(lines[0]) == ("XX", [])
    assert _truth(lines[1]) == ("alpha beta", [beta])


def test_a_canvas_cut_leaves_text_and_spans_on_the_first_piece(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    page = Page(client, owner_headers, owner_project, ("alpha beta",))
    page.tag_line(page.ids[0], "marginalia")
    alpha = page.span("person", 0, 5)
    page.set_spans(page.ids[0], [alpha])

    lines = page.post(
        "lines/split",
        {"line_id": page.ids[0], "cut": {"kind": "line", "points": [[50, 0], [50, 1]]}},
    )

    assert _truth(lines[0]) == ("alpha beta", [alpha])
    assert _truth(lines[1]) is None
    assert lines[1]["tag_id"] == page.tags["structure:marginalia"]


def test_a_merge_concatenates_spans_and_keeps_or_takes_a_line_tag(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    page = Page(client, owner_headers, owner_project, ("alpha", "beta gamma", "delta"))
    page.tag_line(page.ids[1], "heading")
    page.tag_line(page.ids[2], "marginalia")
    lp = page.span("person", 1, 3)  # "lph"
    gamma = page.span("place", 5, 5)
    page.set_spans(page.ids[0], [lp])
    page.set_spans(page.ids[1], [gamma])

    # The survivor (first with ground truth) has no tag: it takes the first one.
    merged = page.post("lines/merge", {"line_ids": page.ids[:2]})
    survivor = next(line for line in merged if line["id"] == page.ids[0])
    assert _truth(survivor) == ("alpha beta gamma", [lp, {**gamma, "offset": 11}])
    assert survivor["tag_id"] == page.tags["structure:heading"]

    # Now it has one, and keeps it over the next piece's.
    delta = page.span("date", 0, 5)
    page.set_spans(page.ids[2], [delta])
    merged = page.post("lines/merge", {"line_ids": [page.ids[0], page.ids[2]]})
    assert len(merged) == 1
    assert _truth(merged[0]) == (
        "alpha beta gamma delta",
        [lp, {**gamma, "offset": 11}, {**delta, "offset": 17}],
    )
    assert merged[0]["tag_id"] == page.tags["structure:heading"]


def test_a_bulk_delete_takes_spans_with_the_rows_and_leaves_the_rest(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    page = Page(client, owner_headers, owner_project, ("alpha", "beta"))
    alpha, beta = page.span("person", 0, 5), page.span("place", 0, 4)
    page.set_spans(page.ids[0], [alpha])
    page.set_spans(page.ids[1], [beta])
    page.tag_line(page.ids[1], "heading")

    lines = page.post("lines/bulk-delete", {"line_ids": [page.ids[0]]})

    assert [line["id"] for line in lines] == [page.ids[1]]
    assert _truth(lines[0]) == ("beta", [beta])
    assert lines[0]["tag_id"] == page.tags["structure:heading"]
