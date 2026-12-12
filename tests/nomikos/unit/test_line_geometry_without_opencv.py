"""The platform API's geometry paths run without opencv or pyclipper.

The production image installs only the ``platform-prod`` dependency group,
which has shapely (and so numpy) but neither ``cv2`` nor ``pyclipper``. Union
merge, split, segment ingest and the health envelope merge all call
``tidy_ring``; this runs each of them in a fresh interpreter where both
libraries are unimportable.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

from tests.fixtures.paths import REPO_ROOT

SCRIPT = textwrap.dedent(
    """
    import math
    import sys
    import uuid

    sys.modules["cv2"] = None
    sys.modules["pyclipper"] = None

    import infrastructure.models  # noqa: F401  (registers every ORM mapper)
    from backend.annotation.application.line_shapes import split_at_x, union_polygon_group
    from backend.annotation.application.segment_health.geometry import merge_polygon_group
    from backend.document.application.segment_merge_service import _kraken_line
    from backend.ml.domain.segment import CanonicalLine


    def wavy(y0, y1, count):
        top = [[x * 2.0, y0 + round(math.sin(x / 7.0), 1)] for x in range(count)]
        bottom = [[x * 2.0, y1 + round(math.sin(x / 5.0), 1)] for x in range(count)]
        return top + bottom[::-1]


    upper = [[0, 0], [100, 0], [100, 10], [0, 10]]
    lower = [[0, 11], [90, 11], [90, 10], [100, 10], [100, 20], [0, 20]]
    merged = union_polygon_group([upper, lower])
    assert sorted(map(tuple, merged)) == [(0, 0), (0, 20), (100, 0), (100, 20)], merged

    collinear = [[0, 0], [25, 0], [50, 0], [75, 0], [100, 0], [100, 20], [0, 20]]
    left, right = split_at_x(collinear, 50, rtl=False)
    assert len(left) == 4 and len(right) == 4, (left, right)

    line = wavy(0, 30, 150)
    stored = _kraken_line(
        uuid.uuid4(),
        CanonicalLine(
            external_id="l1",
            order=0,
            baseline={"points": [[0, 20], [298, 20]]},
            mask={"points": line},
            points=line,
        ),
        {},
        uuid.uuid4(),
        uuid.uuid4(),
    )
    assert 4 <= len(stored.points) < len(line), len(stored.points)
    assert stored.mask["points"] == stored.points

    envelope = merge_polygon_group([wavy(0, 30, 200), wavy(31, 60, 200)])
    assert 4 <= len(envelope) <= 256, len(envelope)

    assert sys.modules["cv2"] is None and sys.modules["pyclipper"] is None
    print("ok", len(merged), len(left), len(stored.points), len(envelope))
    """
)


def test_merge_split_ingest_and_envelope_run_without_cv2_or_pyclipper() -> None:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "nomikos"), str(REPO_ROOT)]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    result = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
        check=False,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("ok"), result.stdout
