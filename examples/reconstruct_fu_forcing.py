"""Recover a constrained heating *candidate* from the published Fig. S8 EPS.

Source: Fu et al. (2024), https://doi.org/10.1126/sciadv.adk9250.
CC BY 4.0 code/figure archive, https://doi.org/10.5281/zenodo.10822010,
member Pakistan/figs/figs7.eps. This independent digitization is not the
authors' original simulation input. The unidentified tail is an assumption.
Supply the exact public EPS yourself; this script never downloads or executes it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from functools import partial
from itertools import pairwise
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eps", type=Path, required=True, help="User-supplied public Fig. S8 EPS member"
    )
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise ImportError(
            "Reconstructing the Fu et al. (2024) forcing requires SciPy; install it with "
            "`python -m pip install 'openlbm[aim]'` or `python -m pip install scipy`."
        ) from exc
    HERE = args.output
    EPS = args.eps
    SHA = "50a7404c462fa4722251fdec8434ff65632f67c5c4174814831ebb0c3176d0fb"
    require(EPS.stat().st_size == 552237, "Unexpected public figure member size")
    raw = EPS.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SHA, "Unexpected public figure member SHA256")
    HERE.mkdir(mode=0o700, exist_ok=False)
    eps = raw.decode("latin-1")
    num = r"[-+]?\d+(?:\.\d+)?"
    point = r"(" + num + r") (" + num + r") [ml]\n"
    colors = [
        "0.998 0.927 0.893",
        "0.994 0.846 0.781",
        "0.988 0.727 0.624",
        "0.988 0.606 0.485",
        "0.986 0.477 0.352",
        "0.964 0.338 0.240",
        "0.903 0.199 0.158",
        "0.788 0.092 0.112",
        "0.676 0.066 0.088",
    ]
    # Plot geometry read directly from exact panel paths, shared horizontal scales.
    x0 = 19.640625
    xp = 261.560625
    map_scale = 2.88
    profile_scale = 8.64
    yb = [298.065625, 162.705625, 27.345625]
    mu, weights = np.polynomial.legendre.leggauss(64)
    lat = np.rad2deg(np.arcsin(mu))
    lon = np.arange(128) * 360 / 128
    plotlat = np.round(lat, 3)
    profiles = []
    sigmas = []
    red = list(
        re.finditer(
            r"1\.000 0\.000 0\.000 setrgbcolor\ngsave\n[^\n]*clipbox\n((?:"
            + num
            + r" "
            + num
            + r" [ml]\n)+)stroke",
            eps,
        )
    )
    require(len(red) == 3, "Vector geometry constraint failed: len(red)==3")
    for i, m in enumerate(red):
        xy = np.array([(float(x), float(y)) for x, y in re.findall(point, m[1])])
        require(xy.shape == (20, 2), "Vector geometry constraint failed: xy.shape==(20,2)")
        profiles.append((xy[:, 0] - xp) / profile_scale)
        sigmas.append((xy[:, 1] - yb[i]) / 115.2)
    require(
        np.array_equal(profiles[0], profiles[1]),
        "Vector geometry constraint failed: np.array_equal(profiles[0],profiles[1])",
    )
    require(
        max(np.max(abs(s - sigmas[0])) for s in sigmas) < 1e-12,
        "Vector geometry constraint failed: max(np.max(abs(s-sigmas[0])) for s in sigmas)<1e-12",
    )
    sigma = sigmas[0]
    require(
        np.all(np.diff(sigma) < 0) and np.argmax(profiles[0]) == 8 and np.argmax(profiles[2]) == 8,
        "Unexpected sigma order or peak level",
    )

    def paths_before(lim0, lim1, color):
        lines = eps[lim0:lim1].splitlines()
        key = color + " setrgbcolor"
        hits = [
            i
            for i, line in enumerate(lines)
            if line == key and i + 1 < len(lines) and lines[i + 1] == "fill"
        ]
        if len(hits) != 1:
            return []
        i = hits[0] - 1
        rev = []
        ptn = re.compile(r"^(" + num + r") (" + num + r") [ml]$")
        while i >= 0 and (lines[i] == "cl" or ptn.fullmatch(lines[i])):
            rev.append(lines[i])
            i -= 1
        text = "\n".join(rev[::-1]) + "\n"
        return [
            np.array([(float(x), float(y)) for x, y in re.findall(point, p)])
            for p in text.split("cl\n")
            if p.strip()
        ]

    def edge(x, y, y0, level):
        # Linear geographic PlateCarree; grid latitude rounded to .001 degree.
        lo = (x - x0) / map_scale + 60
        la = (y - y0) / map_scale + 15
        i = int(np.argmin(abs(lon - lo)))
        j = int(np.argmin(abs(plotlat - la)))
        xfixed = abs(lon[i] - lo) < 3e-7
        yfixed = abs(plotlat[j] - la) < 3e-7
        if xfixed and yfixed:
            return [i, j, i, j, 0.0, float(level)]
        if xfixed:
            jp = int(np.searchsorted(plotlat, la))
            require(0 < jp < len(lat), "Vector geometry constraint failed: 0<jp<len(lat)")
            t = (la - plotlat[jp - 1]) / (plotlat[jp] - plotlat[jp - 1])
            return [i, jp - 1, i, jp, float(t), float(level)]
        if yfixed:
            ip = int(np.searchsorted(lon, lo))
            require(0 < ip < len(lon), "Vector geometry constraint failed: 0<ip<len(lon)")
            t = (lo - lon[ip - 1]) / (lon[ip] - lon[ip - 1])
            return [ip - 1, j, ip, j, float(t), float(level)]
        raise ValueError(f"not mesh edge: {lo},{la}")

    def obs_for(panel):
        start = red[panel - 1].end() if panel else eps.find("%%EndProlog")
        end = red[panel].start()
        paths = []
        for c in colors:
            a = paths_before(start, end, c)
            if not a:
                break
            paths.append(a)
        require(len(paths) == (7 if panel == 2 else 9), len(paths))
        # Each ring's inner polygon is shared exactly with the next outer polygon.
        for a, b in pairwise(paths):
            require(
                len(a) == 2 and {tuple(x) for x in a[1]} == {tuple(x) for x in b[0]},
                "Adjacent contour rings do not share vertices",
            )
        require(len(paths[-1]) == 1, "Vector geometry constraint failed: len(paths[-1])==1")
        obs = [edge(x, y, yb[panel], 1.0 + 0.8 * k) for k, a in enumerate(paths) for x, y in a[0]]
        return obs

    observations = [obs_for(i) for i in range(3)]
    # Exp1 and Exp2 map same forcing. Coordinate rounding at plot geometry's translation can
    # introduce only sub-ULP fractions; verify numerical equivalence rather than copy guesses.
    require(
        len(observations[0]) == len(observations[1]),
        "Vector geometry constraint failed: len(observations[0])==len(observations[1])",
    )
    require(
        np.allclose(np.array(observations[0]), np.array(observations[1]), rtol=0, atol=1e-12),
        "Exp1 and Exp2 figure heating constraints differ",
    )
    xx, yy = np.meshgrid(lon, lat)
    arrays = {
        "digitized_sigma_full_surface_to_top": sigma,
        "latitude_south_first_deg": lat,
        "longitude_east_deg": lon,
        "gaussian_weights_south_first": weights,
    }
    manifest = {
        "source_doi": "10.5281/zenodo.10822010",
        "paper_doi": "10.1126/sciadv.adk9250",
        "source_eps_sha256": SHA,
        "source_member": "Pakistan/figs/figs7.eps",
        "license": "CC BY 4.0",
        "attribution": (
            "Fu, Zheng-Hang; Zhou, Wen; Xie, Shang-Ping; Zhang, Ruhua; Wang, Xudong (2024); "
            "independent digitization, not original arrays"
        ),
        "warning": (
            "Independently digitized vector contours and provisional unknown tails; "
            "not the authors raw forcing or response."
        ),
        "shape_order": "sigma surface-to-top, lat south-to-north, lon east; all heating K/s",
        "cases": {},
        "experiment_cases": {"1": "pnwi", "2": "pnwi", "3": "central_india"},
    }
    digit = {
        "eps_sha256": SHA,
        "sigma": sigma.tolist(),
        "lat_exact": lat.tolist(),
        "lat_plot_rounded": plotlat.tolist(),
        "lon": lon.tolist(),
        "native_plot_samples_K_per_day": [x.tolist() for x in profiles],
        "cases": {},
    }
    for name, panel, slo, sla in [("pnwi", 0, 73.125, 29.301), ("central_india", 2, 78.75, 23.720)]:
        profile = profiles[panel]
        obs = observations[panel]
        ii = int(np.argmin(abs(lon - slo)))
        jj = int(np.argmin(abs(plotlat - sla)))
        require(
            abs(lon[ii] - slo) < 1e-9 and abs(plotlat[jj] - sla) < 1e-6,
            "Marked central point does not match native grid",
        )
        # Independently sampled plotted level 8 central point.
        constraints = [*obs, [ii, jj, ii, jj, 0.0, float(profile[8])]]
        nodes = sorted({(i, j) for a in constraints for i, j in (a[0:2], a[2:4])})
        index = {k: i for i, k in enumerate(nodes)}
        M = np.zeros((len(constraints), len(nodes)))
        b = np.array([x[-1] for x in constraints])
        for r, (i0, j0, i1, j1, t, _target) in enumerate(constraints):
            M[r, index[i0, j0]] += 1.0 - t
            M[r, index[i1, j1]] += t
        vals, _res, rank, sing = np.linalg.lstsq(M, b, rcond=None)
        require(rank == len(nodes) and min(vals) > -5e-7, (rank, len(nodes), min(vals)))
        require(len(nodes) == (21 if name == "pnwi" else 22), len(nodes))
        require(
            np.max(abs(M @ vals - b)) < 1e-6,
            "Vector geometry constraint failed: np.max(abs(M@vals-b))<1e-6",
        )
        ndlon = np.array([lon[i] for i, j in nodes])
        ndlat = np.array([lat[j] for i, j in nodes])

        def gauss(p, x, y):
            amp, cx, cy, sx, sy = p
            dx = (x - cx + 180) % 360 - 180
            dy = y - cy
            return amp * np.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2))

        def resid(p, subset=None, matrix=M, node_lon=ndlon, node_lat=ndlat, target=b):
            r = matrix @ gauss(p, node_lon, node_lat) - target
            return r if subset is None else r[subset]

        xinit = [profile[8], slo, sla, 3.0, 3.0]
        bounds = ([0, 60, 15, 0.15, 0.15], [30, 140, 55, 30, 30])
        fit = least_squares(resid, xinit, bounds=bounds, xtol=1e-13, ftol=1e-13, gtol=1e-13)
        pars = fit.x
        anch = pars.copy()
        anch[0] *= profile[8] / gauss(pars, lon[ii], lat[jj])
        Hgauss = gauss(anch, xx, yy)
        primary = np.minimum(Hgauss, 0.999999)
        known = np.zeros((64, 128), bool)
        for (i, j), val in zip(nodes, vals, strict=True):
            primary[j, i] = max(0.0, val)
            known[j, i] = True
        primary[jj, ii] = profile[8]
        heldout = {}
        for lev in sorted({a[-1] for a in obs}):
            sel = np.abs(b - lev) > 1e-8
            f2 = least_squares(
                partial(resid, subset=sel), pars, bounds=bounds, xtol=1e-12, ftol=1e-12, gtol=1e-12
            )
            heldout[str(round(lev, 3))] = float(np.sqrt(np.mean(resid(f2.x, ~sel) ** 2)))
        digit["cases"][name] = {
            "observations": obs,
            "sample": [ii, jj, float(profile[8])],
            "linear_rank": int(rank),
            "linear_condition": float(sing[0] / sing[-1]),
            "nodes": [
                {
                    "lon_index": i,
                    "lat_index_south_first": j,
                    "raw_K_day": float(v),
                    "candidate_K_day": float(primary[j, i]),
                }
                for (i, j), v in zip(nodes, vals, strict=True)
            ],
            "fit_unanchored_amp_center_lon_center_lat_std_lon_std_lat": pars.tolist(),
            "fit_sample_anchored_amp_center_lon_center_lat_std_lon_std_lat": anch.tolist(),
            "heldout_threshold_RMSE_K_day": heldout,
        }
        manifest["cases"][name] = {}
        for method, H in [
            ("visible_nodes_plus_bounded_tail", primary),
            ("smooth_gaussian", Hgauss),
        ]:
            Q = H[None, :, :] * (profile / profile[8])[:, None, None] / 86400.0
            require(
                Q.shape == (20, 64, 128) and np.isfinite(Q).all() and Q.min() >= 0,
                "Invalid thermal candidate shape or values",
            )
            require(
                np.max(abs(Q[:, jj, ii] * 86400 - profile)) < 1e-12,
                "Vector geometry constraint failed: np.max(abs(Q[:,jj,ii]*86400-profile))<1e-12",
            )
            vs = np.array([H[j, i] for i, j in nodes])
            err = (M @ vs - b)[:-1]
            rmse = float(np.sqrt(np.mean(err**2)))
            mx = float(np.max(abs(err)))
            if method == "visible_nodes_plus_bounded_tail":
                require(mx < 1e-6, "Vector geometry constraint failed: mx<1e-6")
            manifest["cases"][name][method] = {
                "constraint_RMSE_K_per_day": rmse,
                "constraint_maxabs_K_per_day": mx,
                "identified_nodes": int(known.sum()),
                "unknown_nodes": int(known.size - known.sum()),
                "peak_K_per_day": float(H.max()),
                "nodes_ge_1": int((H >= 1).sum()),
                "area_weighted_level8_mean_K_day": float(
                    np.sum(H * weights[:, None]) / (2 * len(lon))
                ),
            }
            arrays[f"{name}_{method}_heating_K_per_s"] = Q
            arrays[f"{name}_{method}_level8_K_per_day"] = H
        arrays[f"{name}_identified_level8_mask"] = known

    def exclusive_json(path, obj):
        with path.open("x") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write("\n")

    exclusive_json(HERE / "digitized_forcing_recovered.json", digit)
    with (HERE / "forcing_candidates.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)
    manifest["candidate_npz_sha256"] = hashlib.sha256(
        (HERE / "forcing_candidates.npz").read_bytes()
    ).hexdigest()
    manifest["digitized_json_sha256"] = hashlib.sha256(
        (HERE / "digitized_forcing_recovered.json").read_bytes()
    ).hexdigest()
    exclusive_json(HERE / "forcing_candidates_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
