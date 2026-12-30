"""Overview asks for a first job instead of opening on a made-up one."""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from app import template

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")
OVERVIEW = template.load("workloads.html")
EXAMPLE = {"job_id": "training-run", "setup_id": "example",
           "dataset_id": "example", "device_id": "example"}


def _run(names, script):
    """Run some of the page's own functions."""
    lines = OVERVIEW.splitlines()
    source = []
    for name in names:
        start = next(i for i, row in enumerate(lines) if row.startswith(f"function {name}("))
        end = start + 1
        while not lines[end].startswith(("function ", "async function ", "var ", "/*",
                                         "document.", "STARTS.")):
            end += 1
        source += lines[start:end]
    done = subprocess.run([NODE, "-"], input="\n".join(source) + "\n" + script,
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@needs_node
@pytest.mark.parametrize("kept, asks", [
    (None, True),
    ({"jobs": []}, True),
    # Kept before the page asked: the untouched example is not somebody's job.
    ({"jobs": [EXAMPLE]}, True),
    ({"jobs": [{**EXAMPLE, "device_id": "detected-1"}]}, False),
    ({"jobs": [{**EXAMPLE, "job_id": "mine"}]}, False),
    ({"jobs": [EXAMPLE, EXAMPLE]}, False),
    # Choosing the example on purpose keeps it.
    ({"started": True, "jobs": [EXAMPLE]}, False),
    ({"started": False, "jobs": [{**EXAMPLE, "device_id": "detected-1"}]}, True),
])
def test_it_asks_until_there_is_a_job(kept, asks):
    assert _run(["needsFirstJob"],
                f"console.log(needsFirstJob({json.dumps(kept)}))") is asks


@needs_node
def test_it_names_what_is_still_to_choose():
    parts = [["setup_id", "a model setup"], ["dataset_id", "some data"],
             ["device_id", "a device"]]
    found = _run(["askFor"], f"var p={json.dumps(parts)};console.log(JSON.stringify("
                             "[askFor(p),askFor(p.slice(0,2)),askFor(p.slice(1,2))]))")
    assert found == ["Choose a model setup, some data and a device.",
                     "Choose a model setup and some data.", "Choose some data."]


@needs_node
@pytest.mark.parametrize("hours, allowed", [
    (0.3, "24"), (22.9, "24"), (23.5, "48"), (40, "48"), (400, "48")])
def test_the_time_allowed_fits_the_job(hours, allowed):
    assert _run(["fitTime"], f"""
var list={{value:"24",querySelectorAll:function(){{return this.options}},options:["6","12","24","48"].map(function(v){{return{{value:v}}}})}},due="24";
var document={{getElementById:function(){{return list}}}};
function value(root,name){{return name==="runtime_hours"?"{hours}":due}}
function applyTimeframe(){{due=list.value}}
fitTime({{}});console.log(JSON.stringify([list.value,due,fitTime({{}})]))"""
                ) == [allowed, allowed, False]


def test_the_start_is_not_mistaken_for_a_job():
    start = OVERVIEW[OVERVIEW.index('id="startJob"'):OVERVIEW.index('id="askPlan"')]
    # Overview finds jobs and their fields by these.
    assert "data-job" not in start and "data-field" not in start
    assert 'type="submit">Show the plans<' in start
    assert 'id="startExample"' in start
