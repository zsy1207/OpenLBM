# Standalone assert-based tests, intentionally matching the project test-assert convention.
# ruff: noqa: S101
"""Synthetic operational checkpoint tests. No production module or native action."""

import copy  # noqa: I001
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import fd_runner as runner

assert "openlbm" not in sys.modules


def exercise(root):
    out = root / "new"
    old = root / "old"
    out.mkdir()
    old.mkdir()
    report = dict(
        status="started",
        policy=runner.POLICY,
        manifest_sha256="1" * 64,
        provenance={"native_version": None},
        cases=[],
    )
    runner.write_json(out / "run.json", report)
    runner.write_json(old / "run.json", report)
    # Successful cases with synthetic metrics: the old procedure wrote each
    # global checkpoint; incremental shards must preserve final bytes.
    for index in range(3):
        c = dict(case_id=f"toy_{index}", status="started", directions=[])
        report["cases"].append(c)
        for phase in range(3):
            if phase == 1:
                report["provenance"]["native_version"] = "toy"
                c["directions"].append({"direction": "a", "passed": True, "x": [0.1, 0.2]})
            if phase == 2:
                c["directions"].append({"direction": "b", "passed": True, "x": [0.3, 0.4]})
                c.update(status="pass", arrays={"file": f"toy_{index}.npz", "sha256": "a" * 64})
            runner.write_json(old / "run.json", report)
            runner.checkpoint_case(out, report, c)
            rec = runner.recover_checkpoint(out)
            assert rec["status"] == "partial_checkpoint" and rec["cases"] == report["cases"]
            assert rec["provenance"] == report["provenance"]
            assert runner.load_json(out / "run.json")["cases"] == []
    # Simulate a hard kill during a temporary file write. Only complete
    # atomically replaced shards must be visible and none becomes a pass.
    (out / "checkpoint" / "case-0002.json.tmp").write_text('{"torn":')
    complete = runner.recover_checkpoint(out)
    assert complete["cases"] == report["cases"] and complete["status"] == "partial_checkpoint"
    (out / "checkpoint" / "case-0002.json.tmp").unlink()
    # Completed final serialization is byte equivalent, including case order.
    report["status"] = "pass"
    report["end_utc"] = "2000-01-01T00:00:00Z"
    runner.write_json(old / "run.json", report)
    runner.write_json(out / "run.json", report)
    assert (old / "run.json").read_bytes() == (out / "run.json").read_bytes()

    # New interrupted run with a true provisional numerical failure.
    fail = root / "failure"
    fail.mkdir()
    r = copy.deepcopy(report)
    r["status"] = "started"
    r["cases"] = []
    runner.write_json(fail / "run.json", r)
    c = dict(case_id="bad_case", status="started", directions=[])
    r["cases"].append(c)
    runner.checkpoint_case(fail, r, c)
    c["directions"].append({"direction": "misfit", "passed": False, "value": 1.0})
    runner.checkpoint_case(fail, r, c)
    assert runner.load_json(fail / "run.json") == r  # immediate global failure evidence
    prior = runner.load_json(fail / "checkpoint/case-0000.json")

    # Inject replace failure after creating a .tmp; confirm previous
    # valid checkpoint remains recoverable, exactly, rather than advancing.
    c["directions"].append({"direction": "interrupted", "passed": True})
    original_replace = Path.replace

    def interrupt(source, target):
        if source.name == "case-0000.json.tmp":
            raise OSError("synthetic interrupted atomic replace")
        return original_replace(source, target)

    with patch.object(Path, "replace", interrupt):
        try:
            runner.checkpoint_case(fail, r, c)
        except OSError:
            pass
        else:
            raise AssertionError("expected interrupted checkpoint")
    rec = runner.recover_checkpoint(fail)
    assert rec["status"] == "partial_checkpoint" and rec["cases"] == [prior]
    assert runner.load_json(fail / "run.json")["cases"] == [prior]
    # Non-contiguous shards must not masquerade as a coherent partial run.
    (fail / "checkpoint/case-0002.json").write_text(json.dumps(c))
    try:
        runner.recover_checkpoint(fail)
    except ValueError:
        pass
    else:
        raise AssertionError("unexpected non-contiguous recovery")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        exercise(Path(td))
    assert "openlbm" not in sys.modules
    print("incremental checkpoint: old/new final JSON byte-identical; immediate failure retained")
    print("interrupted atomic replace recovered prior shard; incomplete/gapped run never passes")
    print("no native action, solver, scientific computation or external transfer")
