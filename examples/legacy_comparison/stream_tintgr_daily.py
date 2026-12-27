"""Optional, bounded-memory NPZ writer for an already configured LegacyTintgrDry.

The model's public daily iterator does the integration. This example does not
register a historical comparison, change model settings, or read old outputs.
"""

from __future__ import annotations

import errno
import logging
import math
import os
import shutil
import tempfile
import zipfile
from contextlib import ExitStack, contextmanager
from numbers import Integral
from pathlib import Path

import numpy as np

_FIELDS = ("u", "v", "T", "ps_Pa")
_DIAGNOSTIC_FIELDS = {
    "w_Pa_s": "W",
    "z_m": "Z",
    "psi_m2_s": "psi",
    "chi_m2_s": "chi",
}
_AXES = ("sigma", "sigma_half", "lat_north_to_south", "lon", "gaussian_weights")
_DAY = 86400
_LOG = logging.getLogger(__name__)


@contextmanager
def _temporary_spool(parent):
    folder = Path(tempfile.mkdtemp(prefix=".openlbm-spool-", dir=parent))
    try:
        yield folder
    except BaseException:
        try:
            shutil.rmtree(folder)
        except OSError:
            _LOG.warning("Could not remove incomplete spool %s", folder, exc_info=True)
        raise
    else:
        try:
            shutil.rmtree(folder)
        except OSError:
            _LOG.warning(
                "Could not remove completed spool %s; not publishing", folder, exc_info=True
            )
            raise


def _write_field(fp, values):
    raw = memoryview(np.ascontiguousarray(values)).cast("B")
    if fp.write(raw) != raw.nbytes:
        raise OSError("short write in daily field spool")


def _check_space(dest_parent, spool_parent, minimum_bytes):
    # Logical uncompressed payload only. A quota/another writer can still
    # cause ENOSPC even if both preflight checks pass.
    scratch_free = shutil.disk_usage(spool_parent).free
    dest_free = shutil.disk_usage(dest_parent).free
    same_device = spool_parent.stat().st_dev == dest_parent.stat().st_dev
    required = (2 if same_device else 1) * minimum_bytes
    if min(scratch_free, dest_free) < required:
        raise OSError(errno.ENOSPC, f"daily spool/archive need at least {required} free bytes")


def _validated_axes(axes):
    if set(axes) != set(_AXES):
        raise ValueError(f"axes must contain exactly {_AXES}")
    result = {}
    for k in _AXES:
        raw = np.asanyarray(axes[k])
        if np.ma.isMaskedArray(raw) or raw.dtype.kind not in "fiu":
            raise ValueError(f"{k} must be an unmasked real numeric axis")
        a = np.array(raw, dtype=np.float64, order="C", copy=True)
        if a.ndim != 1 or not a.size or not np.isfinite(a).all():
            raise ValueError(f"invalid {k} axis")
        result[k] = a
    if (
        len(result["sigma_half"]) != len(result["sigma"]) + 1
        or len(result["gaussian_weights"]) != len(result["lat_north_to_south"])
        or not np.all(np.diff(result["lat_north_to_south"]) < 0)
        or not np.all(np.diff(result["lon"]) > 0)
        or not np.all(result["gaussian_weights"] > 0)
    ):
        raise ValueError("invalid vertical/latitude/longitude axis dimensions or orientation")
    sig, half = result["sigma"], result["sigma_half"]
    a, b = half[:-1], half[1:]
    if (
        not np.all((np.minimum(a, b) < sig) & (sig < np.maximum(a, b)))
        or not (
            (half[0] == 0 and half[-1] == 1 and np.all(a < b))
            or (half[0] == 1 and half[-1] == 0 and np.all(a > b))
        )
        or np.any(np.abs(result["lat_north_to_south"]) > 90)
    ):
        raise ValueError("invalid sigma bracketing or latitude range")
    return result


def write_daily_npz(
    stepper, *, total_days, axes, destination, resume=None, scratch_dir=None, diagnostics=False
):
    """Write only new complete days and return their final two-level checkpoint.

    `axes` must describe this stepper's physical input, including original
    north-first coordinates and weights. The daily iterator carries no axes; this
    writer checks shape/order but cannot certify that labels match the stepper.
    `total_days` is the absolute end day,
    not an additional day count. `resume`, when supplied, is the stepper's
    saved checkpoint. An existing destination is never overwritten. Requires
    hard-link support in the destination directory; no fsync/durability claim.
    With diagnostics=True, include historical W (Pa/s), Z (m), psi and chi
    (m²/s), plus their separate doubled two-level sample clock. Output names
    encode the units: w_Pa_s, z_m, psi_m2_s, chi_m2_s. No humidity output.
    The default four-field archive format remains unchanged.
    """
    if not isinstance(diagnostics, bool):
        raise ValueError("diagnostics must be a bool")
    attributes = {field: field for field in _FIELDS}
    if diagnostics:
        attributes.update(_DIAGNOSTIC_FIELDS)
    fields = tuple(attributes)
    if isinstance(total_days, bool) or not isinstance(total_days, Integral) or total_days < 1:
        raise ValueError("total_days must be a positive integer")
    total_days = int(total_days)
    metadata = _validated_axes(axes)
    dest = Path(destination)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    dt = stepper.delta
    if isinstance(dt, bool) or not isinstance(dt, Integral) or not 0 < dt < _DAY or _DAY % dt:
        raise ValueError("historical delta must divide one day")
    steps = _DAY // dt
    history = None if resume is None else stepper.restore(resume)
    first = 0 if history is None else history.nominal_step // steps
    if (history is not None and history.nominal_step % steps) or first >= total_days:
        raise ValueError("checkpoint must precede the requested end at a day boundary")
    count = total_days - first
    volume = (len(metadata["sigma"]), len(metadata["lat_north_to_south"]), len(metadata["lon"]))
    spool_parent = Path(scratch_dir) if scratch_dir is not None else dest.parent
    k, y, x = volume
    _check_space(dest.parent, spool_parent, 8 * count * ((len(fields) - 1) * k + 1) * y * x)
    clock = {k: [] for k in ("day_sample_count", "day_duration_seconds", "time_midpoint_seconds")}
    if diagnostics:
        clock.update(psi_chi_sample_count=[], psi_chi_duration_seconds=[])
    publish_dir = Path(tempfile.mkdtemp(prefix=".openlbm-publish-", dir=dest.parent))
    staged = publish_dir / "daily.npz"
    published = False
    try:
        with _temporary_spool(spool_parent) as temp:
            seen = 0
            member_sizes = {}
            with ExitStack() as handles:
                streams = {}
                for k in fields:
                    shp = volume[1:] if k == "ps_Pa" else volume
                    fp = handles.enter_context((temp / (k + ".npy")).open("xb"))
                    np.lib.format.write_array_header_1_0(
                        fp,
                        {
                            "descr": np.dtype(np.float64).str,
                            "fortran_order": False,
                            "shape": (count, *shp),
                        },
                    )
                    member_sizes[k] = fp.tell() + 8 * count * math.prod(shp)
                    streams[k] = fp
                options = {"diagnostics": True} if diagnostics else {}
                for day in stepper.days(total_days=total_days, history=history, **options):
                    index = first + seen
                    expected_count = steps - int(index == 0)
                    if (
                        index >= total_days
                        or day.day_index != index
                        or day.sample_count != expected_count
                        or day.duration_seconds != expected_count * dt
                        or day.nominal_midpoint_seconds != index * _DAY + _DAY // 2
                        or day.terminal_history.bootstrap_stages != 2
                        or day.terminal_history.nominal_step != (index + 1) * steps
                    ):
                        raise ValueError("unexpected historical sampling or terminal clock")
                    if diagnostics and (
                        day.psi_chi_sample_count != 2 * expected_count
                        or day.psi_chi_duration_seconds != 2 * expected_count * dt
                    ):
                        raise ValueError("unexpected historical psi/chi sampling")
                    for k in fields:
                        a = np.asanyarray(getattr(day, attributes[k]))
                        shp = volume[1:] if k == "ps_Pa" else volume
                        if (
                            np.ma.isMaskedArray(a)
                            or a.shape != shp
                            or a.dtype != np.float64
                            or not np.isfinite(a).all()
                        ):
                            raise ValueError(f"invalid {k} daily output")
                        _write_field(streams[k], a[..., ::-1, :])
                    clock["day_sample_count"].append(day.sample_count)
                    clock["day_duration_seconds"].append(day.duration_seconds)
                    clock["time_midpoint_seconds"].append(day.nominal_midpoint_seconds)
                    if diagnostics:
                        clock["psi_chi_sample_count"].append(day.psi_chi_sample_count)
                        clock["psi_chi_duration_seconds"].append(day.psi_chi_duration_seconds)
                    seen += 1
                    if seen == count:
                        checkpoint = stepper.checkpoint(day.terminal_history)
                if seen != count:
                    raise ValueError("incomplete daily stream")
            for k in fields:
                if (temp / (k + ".npy")).stat().st_size != member_sizes[k]:
                    raise OSError(f"incomplete {k} NPY spool")
            # A separate temporary member file per field allows bounded-memory
            # assembly of an ordinary, non-interleaved, uncompressed NumPy ZIP.
            with os.fdopen(
                os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
            ) as file:
                with zipfile.ZipFile(file, "w", compression=zipfile.ZIP_STORED) as out:
                    for k in fields:
                        with (
                            (temp / (k + ".npy")).open("rb") as fp,
                            out.open(k + ".npy", "w", force_zip64=True) as member,
                        ):
                            shutil.copyfileobj(fp, member, length=65536)
                    for k, v in (*metadata.items(), *clock.items()):
                        with out.open(k + ".npy", "w", force_zip64=True) as member:
                            np.lib.format.write_array(member, np.asarray(v), allow_pickle=False)
        # Spool cleanup and the whole ZIP close must succeed before publication.
        # Linking a complete stage is atomic and does not replace a racing writer.
        os.link(staged, dest)
        published = True
        return checkpoint
    finally:
        try:
            shutil.rmtree(publish_dir)
        except OSError:
            # A cleanup failure must neither remove a successful result nor
            # mask the original disk-full, permission or no-clobber exception.
            _LOG.warning(
                "Could not remove stage %s (destination published=%s)",
                publish_dir,
                published,
                exc_info=True,
            )
