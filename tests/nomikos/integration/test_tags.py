"""Project tags (ADR 0015): the vocabulary, region and line tags, and inline spans."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.fixtures.paths import MINIMAL_PNG
from tests.nomikos.integration.helpers import assert_api_error, documents_url

pytestmark = pytest.mark.integration


def _box(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _tags_url(project_id: str) -> str:
    return f"/projects/{project_id}/tags"


def _page(client: TestClient, headers: dict[str, str], project_id: str) -> dict:
    """A page with one region and two lines; the first carries ground truth."""
    base = documents_url(project_id)
    document_id = client.post(base, headers=headers, json={"name": "Tagged"}).json()["id"]
    upload = client.post(
        f"{base}/{document_id}/parts",
        headers=headers,
        files={"file": ("page.png", MINIMAL_PNG, "image/png")},
    )
    assert upload.status_code == 201
    part_id = upload.json()["id"]
    part_url = f"{base}/{document_id}/parts/{part_id}"
    lines = client.put(
        f"{part_url}/lines",
        headers=headers,
        json={
            "lines": [
                {"order": 0, "points": _box(0, 0, 100, 20), "approved_text": "Ihs xpc dominus"},
                {"order": 1, "points": _box(0, 40, 100, 60)},
            ]
        },
    )
    assert lines.status_code == 200
    block = client.post(
        f"{part_url}/blocks",
        headers=headers,
        json={"box": {"points": _box(0, 0, 200, 200)}, "assign_contained": False},
    )
    assert block.status_code == 201
    first = lines.json()[0]
    return {
        "document_id": document_id,
        "part_url": part_url,
        "block_id": block.json()["id"],
        "line_ids": [line["id"] for line in lines.json()],
        "text_url": (
            f"{base}/{document_id}/transcriptions/"
            f"{first['line_transcriptions'][0]['transcription_id']}/lines/{first['id']}"
        ),
    }


def _tags(client: TestClient, headers: dict[str, str], project_id: str) -> dict[str, dict]:
    response = client.get(_tags_url(project_id), headers=headers)
    assert response.status_code == 200, response.text
    return {f"{tag['kind']}:{tag['key']}": tag for tag in response.json()}


def _ground_truth(client: TestClient, headers: dict[str, str], page: dict) -> dict:
    lines = client.get(f"{page['part_url']}/lines", headers=headers).json()
    first = next(line for line in lines if line["id"] == page["line_ids"][0])
    return first["line_transcriptions"][0]


# --- Vocabulary ---


def test_first_list_seeds_the_defaults_once(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    project_id = owner_project["id"]
    first = client.get(_tags_url(project_id), headers=owner_headers).json()
    second = client.get(_tags_url(project_id), headers=owner_headers).json()

    assert first == second
    kinds = [tag["kind"] for tag in first]
    assert kinds == sorted(kinds)
    assert kinds.count("structure") == 11 and kinds.count("text") == 9
    keyed = {tag["key"]: tag for tag in first}
    assert keyed["page-number"]["name"] == "Page number"
    assert keyed["nomen-sacrum"]["color"].startswith("#")
    assert all(tag["project_id"] == project_id for tag in first)


def test_create_returns_the_existing_tag_for_a_variant_spelling(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    url = _tags_url(owner_project["id"])
    created = client.post(
        url, headers=owner_headers, json={"kind": "structure", "name": " Running  Title "}
    )
    assert created.status_code == 201, created.text
    assert created.json()["key"] == "running-title"
    assert created.json()["name"] == "Running Title"
    assert created.json()["color"] is None

    again = client.post(
        url, headers=owner_headers, json={"kind": "structure", "name": "running_title"}
    )
    assert again.status_code == 200
    assert again.json()["id"] == created.json()["id"]
    assert again.json()["name"] == "Running Title"

    # The same key in the other kind is another tag.
    text_kind = client.post(
        url, headers=owner_headers, json={"kind": "text", "name": "Running title"}
    )
    assert text_kind.status_code == 201
    assert text_kind.json()["id"] != created.json()["id"]

    # A create before any list still seeded the defaults.
    assert "structure:heading" in _tags(client, owner_headers, owner_project["id"])

    reserved = client.post(
        url, headers=owner_headers, json={"kind": "text", "name": "readingOrder"}
    )
    assert reserved.status_code == 422
    assert_api_error(reserved, code="VALIDATION_ERROR")
    bad_colour = client.post(
        url, headers=owner_headers, json={"kind": "text", "name": "x", "color": "red"}
    )
    assert bad_colour.status_code == 422


def test_rename_recolour_and_rename_collision(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    project_id = owner_project["id"]
    tags = _tags(client, owner_headers, project_id)
    gloss = tags["structure:gloss"]

    renamed = client.patch(
        f"{_tags_url(project_id)}/{gloss['id']}",
        headers=owner_headers,
        json={"name": "Interlinear Gloss", "color": "#123456"},
    )
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["key"] == "interlinear-gloss"
    assert renamed.json()["name"] == "Interlinear Gloss"
    assert renamed.json()["color"] == "#123456"

    cleared = client.patch(
        f"{_tags_url(project_id)}/{gloss['id']}", headers=owner_headers, json={"color": None}
    )
    assert cleared.json()["color"] is None
    assert cleared.json()["key"] == "interlinear-gloss"

    clash = client.patch(
        f"{_tags_url(project_id)}/{gloss['id']}", headers=owner_headers, json={"name": "Heading"}
    )
    assert clash.status_code == 409
    assert_api_error(clash, code="CONFLICT")
    # A text tag called "heading" would not clash: kinds are separate vocabularies.
    unknown = client.patch(
        f"{_tags_url(project_id)}/{gloss['id']}", headers=owner_headers, json={"kind": "text"}
    )
    assert unknown.status_code == 422


def test_non_members_cannot_read_or_change_tags(
    client: TestClient,
    owner_headers: dict[str, str],
    outsider_headers: dict[str, str],
    owner_project: dict,
) -> None:
    project_id = owner_project["id"]
    page = _page(client, owner_headers, project_id)
    heading = _tags(client, owner_headers, project_id)["structure:heading"]

    assert client.get(_tags_url(project_id), headers=outsider_headers).status_code == 403
    created = client.post(
        _tags_url(project_id), headers=outsider_headers, json={"kind": "text", "name": "x"}
    )
    assert created.status_code == 403
    tagged = client.put(
        f"{page['part_url']}/blocks/{page['block_id']}/tag",
        headers=outsider_headers,
        json={"tag_id": heading["id"]},
    )
    assert tagged.status_code == 403
    deleted = client.delete(f"{_tags_url(project_id)}/{heading['id']}", headers=outsider_headers)
    assert deleted.status_code == 403
    assert client.get(_tags_url(project_id), headers={}).status_code == 401


# --- Region and line tags ---


def test_set_and_clear_region_and_line_tags(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    project_id = owner_project["id"]
    page = _page(client, owner_headers, project_id)
    tags = _tags(client, owner_headers, project_id)
    heading, marginalia = tags["structure:heading"], tags["structure:marginalia"]
    block_url = f"{page['part_url']}/blocks/{page['block_id']}/tag"
    line_url = f"{page['part_url']}/lines/{page['line_ids'][1]}/tag"
    before = client.get(f"{page['part_url']}/lines", headers=owner_headers).json()[1]

    block = client.put(block_url, headers=owner_headers, json={"tag_id": heading["id"]})
    assert block.status_code == 200, block.text
    assert block.json()["tag_id"] == heading["id"]
    line = client.put(line_url, headers=owner_headers, json={"tag_id": marginalia["id"]})
    assert line.status_code == 200, line.text
    assert line.json()["tag_id"] == marginalia["id"]
    for field in ("order", "source", "manual_geometry", "points", "block_id"):
        assert line.json()[field] == before[field]

    layout = client.get(f"{page['part_url']}/layout", headers=owner_headers).json()
    assert layout["blocks"][0]["tag_id"] == heading["id"]
    assert [line["tag_id"] for line in layout["lines"]] == [None, marginalia["id"]]

    cleared = client.put(block_url, headers=owner_headers, json={"tag_id": None})
    assert cleared.json()["tag_id"] is None
    assert client.put(line_url, headers=owner_headers, json={}).status_code == 422


def test_region_and_line_tags_must_be_structure_tags_of_this_project(
    client: TestClient,
    owner_headers: dict[str, str],
    owner_project: dict,
) -> None:
    project_id = owner_project["id"]
    page = _page(client, owner_headers, project_id)
    person = _tags(client, owner_headers, project_id)["text:person"]
    other = client.post(
        "/projects", headers=owner_headers, json={"slug": "other-tags", "name": "Other"}
    ).json()
    foreign = _tags(client, owner_headers, other["id"])["structure:heading"]
    block_url = f"{page['part_url']}/blocks/{page['block_id']}/tag"
    line_url = f"{page['part_url']}/lines/{page['line_ids'][0]}/tag"

    for url in (block_url, line_url):
        wrong_kind = client.put(url, headers=owner_headers, json={"tag_id": person["id"]})
        assert wrong_kind.status_code == 422
        assert_api_error(wrong_kind, code="VALIDATION_ERROR")
        other_project = client.put(url, headers=owner_headers, json={"tag_id": foreign["id"]})
        assert other_project.status_code == 422
    missing = client.put(
        f"{page['part_url']}/lines/{page['block_id']}/tag",
        headers=owner_headers,
        json={"tag_id": None},
    )
    assert missing.status_code == 404


# --- Inline spans ---


def test_spans_are_saved_with_the_text_and_checked(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    project_id = owner_project["id"]
    page = _page(client, owner_headers, project_id)
    tags = _tags(client, owner_headers, project_id)
    abbreviation, place = tags["text:abbreviation"], tags["text:place"]
    heading = tags["structure:heading"]

    saved = client.patch(
        page["text_url"],
        headers=owner_headers,
        json={
            "text": "Ihs xpc dominus",
            "text_tags": [
                {"tag_id": place["id"], "offset": 8, "length": 7},
                {"tag_id": abbreviation["id"], "offset": 0, "length": 3},
                {"tag_id": abbreviation["id"], "offset": 0, "length": 3},
            ],
        },
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["text_tags"] == [
        {"tag_id": abbreviation["id"], "offset": 0, "length": 3},
        {"tag_id": place["id"], "offset": 8, "length": 7},
    ]
    assert _ground_truth(client, owner_headers, page)["text_tags"] == saved.json()["text_tags"]

    past_end = client.patch(
        page["text_url"],
        headers=owner_headers,
        json={"text": "Ihs", "text_tags": [{"tag_id": place["id"], "offset": 1, "length": 3}]},
    )
    assert past_end.status_code == 422
    assert "text_tags[0]" in assert_api_error(past_end, code="VALIDATION_ERROR")["message"]
    structure_tag = client.patch(
        page["text_url"],
        headers=owner_headers,
        json={"text": "Ihs", "text_tags": [{"tag_id": heading["id"], "offset": 0, "length": 1}]},
    )
    assert structure_tag.status_code == 422
    # Nothing was written by the refused saves.
    assert _ground_truth(client, owner_headers, page)["text"] == "Ihs xpc dominus"

    cleared = client.patch(
        page["text_url"], headers=owner_headers, json={"text": "Ihs xpc dominus", "text_tags": []}
    )
    assert cleared.json()["text_tags"] == []


def test_spans_follow_the_text_when_it_is_saved_without_them(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    project_id = owner_project["id"]
    page = _page(client, owner_headers, project_id)
    tags = _tags(client, owner_headers, project_id)
    abbreviation, place = tags["text:abbreviation"], tags["text:place"]
    client.patch(
        page["text_url"],
        headers=owner_headers,
        json={
            "text": "Ihs xpc dominus",
            "text_tags": [
                {"tag_id": abbreviation["id"], "offset": 0, "length": 3},
                {"tag_id": place["id"], "offset": 8, "length": 7},
            ],
        },
    )

    edited = client.patch(
        page["text_url"], headers=owner_headers, json={"text": "Iehs xpc dominus"}
    )
    assert edited.status_code == 200
    assert edited.json()["text_tags"] == [
        {"tag_id": abbreviation["id"], "offset": 0, "length": 4},
        {"tag_id": place["id"], "offset": 9, "length": 7},
    ]

    # The bulk line save (the editor's whole-page PUT) shifts them the same way.
    replaced = client.put(
        f"{page['part_url']}/lines",
        headers=owner_headers,
        json={
            "lines": [
                {
                    "id": page["line_ids"][0],
                    "order": 0,
                    "points": _box(0, 0, 100, 20),
                    "approved_text": "Iehs dominus",
                }
            ]
        },
    )
    assert replaced.status_code == 200
    assert replaced.json()[0]["line_transcriptions"][0]["text_tags"] == [
        {"tag_id": abbreviation["id"], "offset": 0, "length": 4},
        {"tag_id": place["id"], "offset": 5, "length": 7},
    ]


# --- Deleting a tag ---


def test_delete_in_use_is_refused_then_cascade_clears_every_use(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    project_id = owner_project["id"]
    page = _page(client, owner_headers, project_id)
    url = _tags_url(project_id)
    region_tag = client.post(
        url, headers=owner_headers, json={"kind": "structure", "name": "Folio"}
    ).json()
    span_tag = client.post(
        url, headers=owner_headers, json={"kind": "text", "name": "Folio"}
    ).json()
    abbreviation = _tags(client, owner_headers, project_id)["text:abbreviation"]
    client.put(
        f"{page['part_url']}/blocks/{page['block_id']}/tag",
        headers=owner_headers,
        json={"tag_id": region_tag["id"]},
    )
    client.put(
        f"{page['part_url']}/lines/{page['line_ids'][1]}/tag",
        headers=owner_headers,
        json={"tag_id": region_tag["id"]},
    )
    client.patch(
        page["text_url"],
        headers=owner_headers,
        json={
            "text": "Ihs xpc dominus",
            "text_tags": [
                {"tag_id": span_tag["id"], "offset": 4, "length": 3},
                {"tag_id": abbreviation["id"], "offset": 0, "length": 3},
            ],
        },
    )

    # One region and one line carry the structure tag; one span carries the text tag.
    for tag, usage_count in ((region_tag, 2), (span_tag, 1)):
        refused = client.delete(f"{url}/{tag['id']}", headers=owner_headers)
        assert refused.status_code == 409
        assert_api_error(refused, code="TAG_IN_USE")
        assert refused.json()["error"]["usage_count"] == usage_count

    for tag in (region_tag, span_tag):
        deleted = client.delete(f"{url}/{tag['id']}?cascade=true", headers=owner_headers)
        assert deleted.status_code == 204

    layout = client.get(f"{page['part_url']}/layout", headers=owner_headers).json()
    assert layout["blocks"][0]["tag_id"] is None
    assert all(line["tag_id"] is None for line in layout["lines"])
    assert _ground_truth(client, owner_headers, page)["text_tags"] == [
        {"tag_id": abbreviation["id"], "offset": 0, "length": 3}
    ]
    keys = _tags(client, owner_headers, project_id)
    assert "structure:folio" not in keys and "text:folio" not in keys

    unused = client.post(url, headers=owner_headers, json={"kind": "text", "name": "Unused"}).json()
    assert client.delete(f"{url}/{unused['id']}", headers=owner_headers).status_code == 204
    assert client.delete(f"{url}/{unused['id']}", headers=owner_headers).status_code == 404


# --- History ---


def test_history_restore_keeps_line_tags_and_spans(
    client: TestClient, owner_headers: dict[str, str], owner_project: dict
) -> None:
    project_id = owner_project["id"]
    page = _page(client, owner_headers, project_id)
    tags = _tags(client, owner_headers, project_id)
    marginalia, abbreviation = tags["structure:marginalia"], tags["text:abbreviation"]
    doomed = client.post(
        _tags_url(project_id), headers=owner_headers, json={"kind": "text", "name": "Doomed"}
    ).json()
    line_id = page["line_ids"][0]
    client.put(
        f"{page['part_url']}/lines/{line_id}/tag",
        headers=owner_headers,
        json={"tag_id": marginalia["id"]},
    )
    spans = [
        {"tag_id": abbreviation["id"], "offset": 0, "length": 3},
        {"tag_id": doomed["id"], "offset": 4, "length": 3},
    ]
    client.patch(
        page["text_url"],
        headers=owner_headers,
        json={"text": "Ihs xpc dominus", "text_tags": spans},
    )
    history_url = f"{page['part_url']}/history"
    snapshot = client.post(history_url, headers=owner_headers).json()
    state = next(line for line in snapshot["state"]["lines"] if line["id"] == line_id)
    assert state["tag_id"] == marginalia["id"]
    assert state["text_tags"] == spans

    # Change everything, and delete one of the tags the snapshot names.
    client.put(
        f"{page['part_url']}/lines/{line_id}/tag", headers=owner_headers, json={"tag_id": None}
    )
    client.patch(page["text_url"], headers=owner_headers, json={"text": "other", "text_tags": []})
    assert (
        client.delete(
            f"{_tags_url(project_id)}/{doomed['id']}?cascade=true", headers=owner_headers
        ).status_code
        == 204
    )

    restored = client.post(f"{history_url}/{snapshot['id']}/restore", headers=owner_headers)
    assert restored.status_code == 200, restored.text
    line = next(line for line in restored.json() if line["id"] == line_id)
    assert line["tag_id"] == marginalia["id"]
    assert line["line_transcriptions"][0]["text"] == "Ihs xpc dominus"
    assert line["line_transcriptions"][0]["text_tags"] == [spans[0]]
    reloaded = client.get(f"{page['part_url']}/lines", headers=owner_headers).json()
    assert reloaded == restored.json()
