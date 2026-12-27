"""The optional disk spool is not the default collector or a scientific oracle."""

import errno
import logging
from pathlib import Path

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm.legacy_tintgr import LegacyTintgrDry


@pytest.fixture
def writer(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples/legacy_comparison")
    )
    import stream_tintgr_daily

    return stream_tintgr_daily


@pytest.fixture
def experiment():
    with DryLBM(
        truncation=3,
        nlev=3,
        num_threads=1,
        vertical_scheme="arakawa_suarez",
        hdiff_momentum_mode="historical_shifted",
        transient_only=True,
        hdiff_order=2,
        hdiff_efold_sec=7200,
    ) as model:
        lat, lon = np.meshgrid(np.deg2rad(model.lat), np.deg2rad(model.lon), indexing="ij")
        profile = model.sigma[:, None, None]
        temp = 235 + 55 * profile + np.sin(lat) * np.cos(lon)
        model.set_basic_state(
            u=np.broadcast_to(4 * np.cos(lat), temp.shape),
            v=np.zeros_like(temp),
            T=temp,
            ps=97000 + 300 * np.sin(lat) * np.cos(lon),
            warn_subtruncation=False,
        )
        force = model.state_grid_to_spec(T=1e-5 * profile * np.cos(lat) * np.sin(lon))
        stepper = LegacyTintgrDry(
            model,
            delta=2400,
            f_spec=force,
            historic_ke=True,
            vor_tau_days=1000,
            div_tau_days=1000,
            temperature_tau_days=1000,
        )
        yield (
            stepper,
            dict(
                sigma=model.sigma,
                sigma_half=model.sigma_half,
                lat_north_to_south=model.lat[::-1],
                lon=model.lon,
                gaussian_weights=model.gauss_weights[::-1],
            ),
        )


def reference(path, days, axes):
    data = {
        k: np.stack([getattr(d, k)[..., ::-1, :].copy() for d in days])
        for k in ("u", "v", "T", "ps_Pa")
    }
    np.savez(
        path,
        **data,
        **axes,
        day_sample_count=[d.sample_count for d in days],
        day_duration_seconds=[d.duration_seconds for d in days],
        time_midpoint_seconds=[d.nominal_midpoint_seconds for d in days],
    )


def test_standard_npz_and_resume(writer, experiment, tmp_path):
    stepper, axes = experiment
    days = list(stepper.days(total_days=3))
    controls = [stepper.checkpoint(d.terminal_history) for d in days]

    def check(actual, expected):
        for k in (
            "current_spec",
            "previous_spec",
            "current_pressure_anomaly_pa",
            "previous_pressure_anomaly_pa",
        ):
            np.testing.assert_array_equal(
                getattr(actual, k).view(np.uint64), getattr(expected, k).view(np.uint64)
            )
        for k in ("nominal_step", "bootstrap_stages", "configuration_sha256"):
            assert getattr(actual, k) == getattr(expected, k)

    saved = None
    for name, selected, end, start, idx in [
        ("full", days, 3, None, 2),
        ("first", days[:1], 1, None, 0),
        ("tail", days[1:], 3, True, 2),
    ]:
        out = tmp_path / (name + ".npz")
        ref = tmp_path / (name + "-expected.npz")
        reference(ref, selected, axes)
        actual = writer.write_daily_npz(
            stepper, total_days=end, axes=axes, destination=out, resume=saved if start else None
        )
        check(actual, controls[idx])
        assert out.read_bytes() == ref.read_bytes()
        if name == "first":
            saved = actual
    assert not list(tmp_path.glob(".openlbm-*"))
    with pytest.raises(ValueError, match="checkpoint"):
        writer.write_daily_npz(
            stepper, total_days=1, axes=axes, destination=tmp_path / "past.npz", resume=saved
        )
    assert not (tmp_path / "past.npz").exists()


@pytest.mark.parametrize(
    "fault", ["spool_header", "pack", "zip_close", "link", "spool_cleanup", "race"]
)
def test_failed_write_leaves_no_incomplete_archive(
    writer, experiment, tmp_path, monkeypatch, fault
):
    stepper, axes = experiment
    out = tmp_path / "result.npz"
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, "injected disk full")

    if fault == "spool_header":
        monkeypatch.setattr(writer.np.lib.format, "write_array_header_1_0", fail)
    elif fault == "pack":
        monkeypatch.setattr(writer.shutil, "copyfileobj", fail)
    elif fault == "link":
        monkeypatch.setattr(writer.os, "link", fail)
    elif fault == "spool_cleanup":
        original = writer.shutil.rmtree

        def bad_cleanup(path, *args, **kwargs):
            original(path, *args, **kwargs)
            if Path(path).name.startswith(".openlbm-spool-"):
                raise OSError(errno.EACCES, "injected spool cleanup failure")

        monkeypatch.setattr(writer.shutil, "rmtree", bad_cleanup)
    elif fault == "zip_close":
        original_close = writer.zipfile.ZipFile.close

        def close_full(self):
            writing = self.mode == "w" and self.fp is not None
            original_close(self)
            if writing:
                raise OSError(errno.ENOSPC, "injected full disk at central directory close")

        monkeypatch.setattr(writer.zipfile.ZipFile, "close", close_full)
    else:
        link = writer.os.link

        def racing_link(src, dst):
            Path(dst).write_bytes(b"winner")
            link(src, dst)

        monkeypatch.setattr(writer.os, "link", racing_link)
    with pytest.raises(OSError):
        writer.write_daily_npz(
            stepper, total_days=1, axes=axes, destination=out, scratch_dir=scratch
        )
    if fault == "race":
        assert out.read_bytes() == b"winner"
    else:
        assert not out.exists()
    assert not list(scratch.iterdir()) and not list(tmp_path.glob(".openlbm-*"))


def test_existing_destination_and_postpublish_cleanup(
    writer, experiment, tmp_path, monkeypatch, caplog
):
    stepper, axes = experiment
    out = tmp_path / "already"
    out.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        writer.write_daily_npz(stepper, total_days=1, axes=axes, destination=out)
    assert out.read_bytes() == b"keep"
    remove = writer.shutil.rmtree

    def bad(path, *args, **kwargs):
        if Path(path).name.startswith(".openlbm-publish-"):
            raise OSError(errno.EACCES, "injected late cleanup failure")
        return remove(path, *args, **kwargs)

    new = tmp_path / "valid.npz"
    with monkeypatch.context() as patch:
        patch.setattr(writer.shutil, "rmtree", bad)
        with caplog.at_level(logging.WARNING):
            checkpoint = writer.write_daily_npz(stepper, total_days=1, axes=axes, destination=new)
    assert checkpoint.nominal_step == 36 and "published=True" in caplog.text
    with np.load(new, allow_pickle=False) as fields:
        assert fields["T"].shape[:2] == (1, 3)
    stages = list(tmp_path.glob(".openlbm-publish-*"))
    assert len(stages) == 1
    remove(stages[0])


def test_short_write_and_cleanup_preserve_primary_failure(
    writer, experiment, tmp_path, monkeypatch, caplog
):
    class Short:
        @staticmethod
        def write(raw):
            return raw.nbytes - 1

    with pytest.raises(OSError, match="short write"):
        writer._write_field(Short(), np.ones((2, 3)))

    stepper, axes = experiment
    cleanup = writer.shutil.rmtree

    def full(*args):
        raise OSError(errno.ENOSPC, "disk full in primary write")

    def denied(path, *args, **kwargs):
        if Path(path).name.startswith(".openlbm-spool-"):
            raise PermissionError("injected cleanup denial")
        return cleanup(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(writer, "_write_field", full)
        patch.setattr(writer.shutil, "rmtree", denied)
        with pytest.raises(OSError) as raised:
            writer.write_daily_npz(
                stepper, total_days=1, axes=axes, destination=tmp_path / "no.npz"
            )
    assert raised.value.errno == errno.ENOSPC and not (tmp_path / "no.npz").exists()
    held = list(tmp_path.glob(".openlbm-spool-*"))
    assert len(held) == 1 and str(held[0]) in caplog.text
    cleanup(held[0])


def test_disk_space_preflight_and_bad_coordinate_labels(writer, experiment, tmp_path, monkeypatch):
    from types import SimpleNamespace

    stepper, axes = experiment
    dest = tmp_path / "out.npz"
    bad = {**axes, "sigma": np.full_like(axes["sigma"], -1)}
    with pytest.raises(ValueError, match="bracketing"):
        writer.write_daily_npz(stepper, total_days=2, axes=bad, destination=dest)
    monkeypatch.setattr(writer.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    monkeypatch.setattr(stepper, "days", lambda **_: pytest.fail("should not start integration"))
    with pytest.raises(OSError) as raised:
        writer.write_daily_npz(stepper, total_days=2, axes=axes, destination=dest)
    assert raised.value.errno == errno.ENOSPC and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("delta", [True, 86400])
def test_invalid_daily_clock_rejected_before_io(writer, experiment, tmp_path, delta):
    from types import SimpleNamespace

    _, axes = experiment
    with pytest.raises(ValueError, match="delta"):
        writer.write_daily_npz(
            SimpleNamespace(delta=delta), total_days=1, axes=axes, destination=tmp_path / "no"
        )
    assert not list(tmp_path.iterdir())


def test_truncated_member_never_published(writer, experiment, tmp_path, monkeypatch):
    stepper, axes = experiment
    original = writer._write_field

    def truncated(fp, values):
        original(fp, values)
        fp.truncate(fp.tell() - 8)
        fp.seek(0, 2)

    monkeypatch.setattr(writer, "_write_field", truncated)
    with pytest.raises(OSError, match=r"incomplete.*spool"):
        writer.write_daily_npz(stepper, total_days=1, axes=axes, destination=tmp_path / "no")
    assert not list(tmp_path.iterdir())
