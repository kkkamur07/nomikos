"""The manual split and bulk delete routes against Postgres (ADR 0014)."""

from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

from tests.nomikos.integration.helpers import (  # noqa: F401
    assert_api_error,
    documents_url,
    make_part,
    return_pooled_connections_before_leaving,
)


def _row(order: int, top: float, text: str | None = None) -> dict:
    row: dict = {
        "order": order,
        "kind": "polygon",
        "points": [[0, top], [100, top], [100, top + 40], [0, top + 40]],
        "source": "manual",
    }
    if text is not None:
        row["approved_text"] = text
    return row


def _page(
    client: TestClient,
    headers: dict[str, str],
    project: dict,
    *,
    name: str,
    texts: tuple[str | None, ...] = (None, None, None),
) -> tuple[str, str, list[str]]:
    document_id, part_id = make_part(client, headers, project, name=name)
    replace = client.put(
        f"{_part_url(project, document_id, part_id)}/lines",
        headers=headers,
        json={"lines": [_row(index, index * 60, text) for index, text in enumerate(texts)]},
    )
    assert replace.status_code == 200, replace.text
    return document_id, part_id, [line["id"] for line in replace.json()]


def _part_url(project: dict, document_id: str, part_id: str) -> str:
    return f"{documents_url(project['id'])}/{document_id}/parts/{part_id}"


def _truth(line: dict) -> str | None:
    rows = [
        row["text"]
        for row in line["line_transcriptions"]
        if row["transcription_kind"] == "ground_truth"
    ]
    return rows[0] if rows else None


def _xs(line: dict) -> tuple[float, float]:
    xs = [point[0] for point in line["points"]]
    return min(xs), max(xs)


# -- split -------------------------------------------------------------------


def test_a_text_offset_split_cuts_where_the_caret_falls_and_divides_the_text(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    document_id, part_id, line_ids = _page(
        client, owner_headers, owner_project, name="Split page", texts=("alpha beta", "x", "y")
    )

    response = client.post(
        f"{_part_url(owner_project, document_id, part_id)}/lines/split",
        headers=owner_headers,
        json={"line_id": line_ids[0], "cut": {"kind": "text_offset", "offset": 6}},
    )

    assert response.status_code == 200, response.text
    lines = response.json()
    assert [line["order"] for line in lines] == [0, 1, 2, 3]
    first, second = lines[0], lines[1]
    assert first["id"] == line_ids[0]
    assert [line["id"] for line in lines[2:]] == line_ids[1:]
    assert _xs(first) == (0, 60) and _xs(second) == (60, 100)
    assert (_truth(first), _truth(second)) == ("alpha", "beta")
    for piece in (first, second):
        assert piece["manual_geometry"] is True
        assert len(piece["baseline"]["points"]) >= 2
        assert piece["mask"] == {"points": piece["points"]}


def test_a_right_to_left_line_gives_its_first_text_to_the_right_piece(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    document_id, part_id, line_ids = _page(
        client, owner_headers, owner_project, name="Syriac split", texts=("ܐܒܓܕ", None, None)
    )

    response = client.post(
        f"{_part_url(owner_project, document_id, part_id)}/lines/split",
        headers=owner_headers,
        json={"line_id": line_ids[0], "cut": {"kind": "text_offset", "offset": 1}},
    )

    assert response.status_code == 200, response.text
    first, second = response.json()[:2]
    assert _xs(first) == (75, 100) and _xs(second) == (0, 75)
    assert (_truth(first), _truth(second)) == ("ܐ", "ܒܓܕ")


def test_text_sent_with_the_offset_is_written_even_on_a_line_without_any(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    document_id, part_id, line_ids = _page(client, owner_headers, owner_project, name="Typed")

    response = client.post(
        f"{_part_url(owner_project, document_id, part_id)}/lines/split",
        headers=owner_headers,
        json={
            "line_id": line_ids[2],
            "cut": {"kind": "text_offset", "offset": 2, "text": "ab cd"},
        },
    )

    assert response.status_code == 200, response.text
    lines = response.json()
    assert [line["order"] for line in lines] == [0, 1, 2, 3]
    assert lines[2]["id"] == line_ids[2]
    assert (_truth(lines[2]), _truth(lines[3])) == ("ab", "cd")


def test_a_drawn_cut_keeps_all_text_on_the_first_piece(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    document_id, part_id, line_ids = _page(
        client, owner_headers, owner_project, name="Drawn cut", texts=("alpha beta", None, None)
    )

    response = client.post(
        f"{_part_url(owner_project, document_id, part_id)}/lines/split",
        headers=owner_headers,
        json={"line_id": line_ids[0], "cut": {"kind": "line", "points": [[30, 10], [30, 30]]}},
    )

    assert response.status_code == 200, response.text
    first, second = response.json()[:2]
    assert _xs(first) == (0, 30) and _xs(second) == (30, 100)
    assert _truth(first) == "alpha beta"
    assert second["line_transcriptions"] == []
    assert len(second["baseline"]["points"]) >= 2


def test_split_refusals_are_422_and_change_nothing(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    document_id, part_id, line_ids = _page(
        client, owner_headers, owner_project, name="Refusals", texts=("abc", None, None)
    )
    url = f"{_part_url(owner_project, document_id, part_id)}/lines/split"
    cuts = [
        (line_ids[0], {"kind": "text_offset", "offset": 0}),
        (line_ids[0], {"kind": "text_offset", "offset": 3}),
        (line_ids[1], {"kind": "text_offset", "offset": 1}),
        (line_ids[0], {"kind": "line", "points": [[0, 500], [100, 500]]}),
        (line_ids[0], {"kind": "line", "points": [[0, 10]]}),
        (line_ids[0], {"kind": "sideways", "offset": 1}),
    ]

    for line_id, cut in cuts:
        response = client.post(url, headers=owner_headers, json={"line_id": line_id, "cut": cut})
        assert response.status_code == 422, (cut, response.text)

    missed = client.post(
        url,
        headers=owner_headers,
        json={"line_id": line_ids[0], "cut": cuts[3][1]},
    )
    assert "cross the segment once" in missed.text
    still = client.get(
        f"{_part_url(owner_project, document_id, part_id)}/lines", headers=owner_headers
    )
    assert [line["id"] for line in still.json()] == line_ids


def test_a_line_from_another_page_cannot_be_split_here(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    document_id, part_id, _line_ids = _page(client, owner_headers, owner_project, name="Here")
    _other_document, _other_part, other_ids = _page(
        client, owner_headers, owner_project, name="There"
    )

    response = client.post(
        f"{_part_url(owner_project, document_id, part_id)}/lines/split",
        headers=owner_headers,
        json={"line_id": other_ids[0], "cut": {"kind": "line", "points": [[30, 0], [30, 40]]}},
    )

    assert response.status_code == 404, response.text
    assert_api_error(response, code="NOT_FOUND")


def test_a_signed_in_outsider_cannot_split_a_line(
    client: TestClient,
    owner_headers: dict[str, str],
    owner_project: dict,
    outsider_headers: dict[str, str],
) -> None:
    document_id, part_id, line_ids = _page(client, owner_headers, owner_project, name="Private")

    response = client.post(
        f"{_part_url(owner_project, document_id, part_id)}/lines/split",
        headers=outsider_headers,
        json={"line_id": line_ids[0], "cut": {"kind": "line", "points": [[30, 0], [30, 40]]}},
    )

    assert response.status_code in (403, 404), response.text
    still = client.get(
        f"{_part_url(owner_project, document_id, part_id)}/lines", headers=owner_headers
    )
    assert len(still.json()) == 3


# -- bulk delete -------------------------------------------------------------


def test_bulk_delete_removes_the_lines_and_renumbers_the_rest(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    document_id, part_id, line_ids = _page(
        client, owner_headers, owner_project, name="Bulk", texts=(None,) * 5
    )

    response = client.post(
        f"{_part_url(owner_project, document_id, part_id)}/lines/bulk-delete",
        headers=owner_headers,
        json={"line_ids": [line_ids[3], line_ids[0], line_ids[1]]},
    )

    assert response.status_code == 200, response.text
    lines = response.json()
    assert [line["id"] for line in lines] == [line_ids[2], line_ids[4]]
    assert [line["order"] for line in lines] == [0, 1]


def test_bulk_delete_with_a_foreign_id_is_a_404_and_deletes_nothing(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    document_id, part_id, line_ids = _page(client, owner_headers, owner_project, name="Bulk 404")
    _other_document, _other_part, other_ids = _page(
        client, owner_headers, owner_project, name="Bulk other"
    )

    response = client.post(
        f"{_part_url(owner_project, document_id, part_id)}/lines/bulk-delete",
        headers=owner_headers,
        json={"line_ids": [line_ids[0], other_ids[0]]},
    )

    assert response.status_code == 404, response.text
    assert_api_error(response, code="NOT_FOUND")
    still = client.get(
        f"{_part_url(owner_project, document_id, part_id)}/lines", headers=owner_headers
    )
    assert [line["id"] for line in still.json()] == line_ids


def test_bulk_delete_request_bounds_are_422(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    document_id, part_id, line_ids = _page(client, owner_headers, owner_project, name="Bounds")
    url = f"{_part_url(owner_project, document_id, part_id)}/lines/bulk-delete"
    bodies = [
        [],
        [line_ids[0], line_ids[0]],
        [str(uuid.uuid4()) for _ in range(501)],
    ]

    for line_id_list in bodies:
        response = client.post(url, headers=owner_headers, json={"line_ids": line_id_list})
        assert response.status_code == 422, response.text


def test_a_signed_in_outsider_cannot_bulk_delete(
    client: TestClient,
    owner_headers: dict[str, str],
    owner_project: dict,
    outsider_headers: dict[str, str],
) -> None:
    document_id, part_id, line_ids = _page(client, owner_headers, owner_project, name="Guarded")

    response = client.post(
        f"{_part_url(owner_project, document_id, part_id)}/lines/bulk-delete",
        headers=outsider_headers,
        json={"line_ids": line_ids},
    )

    assert response.status_code in (403, 404), response.text
    still = client.get(
        f"{_part_url(owner_project, document_id, part_id)}/lines", headers=owner_headers
    )
    assert len(still.json()) == 3
