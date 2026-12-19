#!/usr/bin/env python3
"""Design and render a 60 GHz Fresnel zone plate lens for HLK-LD6002/MR60BHA1.

The script computes Fresnel zone radii and the phase-groove depth for a
3D-printed lens (PP / HIPS / PETG), prints the manufacturing table, writes a
self-contained parametric OpenSCAD file and, if OpenSCAD is installed,
renders ready-to-print STL files in a few seconds.

Examples:
    python3 generate_zone_plate.py --material PP --diameter 150 --focal 90 --render
    python3 generate_zone_plate.py --material PETG --part lens --render
    python3 generate_zone_plate.py --material HIPS --focal 85 --diameter 160 --outdir out

Requires OpenSCAD only for STL rendering (optional --render).
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# er = relative permittivity, rho = density g/cm^3 (for a mass estimate).
MATERIALS = {
    "PP": {"er": 2.25, "rho": 0.905, "note": "low loss, light; prints hot, needs enclosure/brim"},
    "PETG": {"er": 2.60, "rho": 1.270, "note": "easiest to print; higher er -> shallower groove"},
    "HIPS": {"er": 2.50, "rho": 1.040, "note": "easy to print, low loss, natural is opaque"},
}

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "zone_plate_lens.scad"


def zone_radius(n: int, lam: float, focal: float) -> float:
    return math.sqrt(n * lam * focal + (n * lam / 2.0) ** 2)


def design(material: str, lam: float, focal: float, diameter: float,
           rim: float, web: float, er_override: float | None) -> dict:
    if material not in MATERIALS:
        raise SystemExit(f"unknown material {material!r}; choose from {sorted(MATERIALS)}")
    mat = MATERIALS[material]
    er = float(er_override if er_override is not None else mat["er"])
    n_refr = math.sqrt(er)
    groove = lam / (2.0 * (n_refr - 1.0))
    total_t = web + groove

    plate_r = diameter / 2.0
    active_limit = plate_r - rim
    if active_limit <= 0:
        raise SystemExit("rim is too large for the chosen diameter")

    radii = []
    n = 0
    while True:
        r = zone_radius(n + 1, lam, focal)
        if r > active_limit:
            break
        n += 1
        radii.append(r)
    if n == 0:
        raise SystemExit("no complete Fresnel zones fit; increase diameter or reduce rim")

    r_active = radii[-1]
    rim_actual = plate_r - r_active
    widths = [radii[0]] + [radii[i] - radii[i - 1] for i in range(1, n)]

    # Lens plate volume and mass estimate (ears/baffle are additional).
    vol_mm3 = 0.0
    for k in range(1, n + 1):
        r_out = radii[k - 1]
        r_in = radii[k - 2] if k > 1 else 0.0
        thick = total_t if (k % 2 == 1) else web
        vol_mm3 += math.pi * (r_out * r_out - r_in * r_in) * thick
    vol_mm3 += math.pi * (plate_r * plate_r - r_active * r_active) * total_t
    # 4 ears, ~ rectangular tabs, approximate
    ear_len = (plate_r + 16.0) - (r_active + 0.3)
    vol_mm3 += 4 * ear_len * 20.0 * total_t
    mass_g = vol_mm3 / 1000.0 * mat["rho"]

    hpbw_deg = 58.9 * lam / diameter * 1.15
    eta_zone = 0.35  # binary phase FZP + feed taper/spillover, engineering estimate
    gain_dbi = 10.0 * math.log10(eta_zone * (math.pi * diameter / lam) ** 2)
    gain_delta = gain_dbi - 4.0
    range_mult = 10.0 ** (gain_delta / 20.0)

    return {
        "material": material,
        "er": er,
        "n_refr": n_refr,
        "lambda": lam,
        "focal": focal,
        "diameter": diameter,
        "rim_req": rim,
        "rim_actual": rim_actual,
        "web": web,
        "groove": groove,
        "total_t": total_t,
        "zones": n,
        "radii": radii,
        "widths": widths,
        "r_active": r_active,
        "mass_g": mass_g,
        "hpbw_deg": hpbw_deg,
        "gain_dbi": gain_dbi,
        "range_mult": range_mult,
        "note": mat["note"],
    }


def print_design(d: dict) -> None:
    print(f"Material: {d['material']}  er={d['er']:.3f}  n=sqrt(er)={d['n_refr']:.4f}")
    print(f"  note: {d['note']}")
    print(f"  lambda={d['lambda']:.3f} mm  F={d['focal']:.1f} mm  D={d['diameter']:.1f} mm")
    print(f"  phase groove d = lambda/(2*(sqrt(er)-1)) = {d['groove']:.3f} mm")
    print(f"  recessed web = {d['web']:.2f} mm -> total thickness T = {d['total_t']:.2f} mm")
    print(f"  zones N={d['zones']}  active radius={d['r_active']:.2f} mm  "
          f"rim={d['rim_actual']:.2f} mm")
    print(f"  estimated beamwidth ~{d['hpbw_deg']:.1f} deg, "
          f"gain ~{d['gain_dbi']:.1f} dBi (+{d['gain_dbi']-4:.1f} dB vs 4 dBi feed), "
          f"range x{d['range_mult']:.1f}")
    print(f"  lens+ears mass estimate ~{d['mass_g']:.0f} g (100% infill)")
    print()
    print("  n        r_n, mm    zone width, mm    zone type")
    print("  ------------------------------------------------")
    for k, (r, w) in enumerate(zip(d["radii"], d["widths"]), start=1):
        kind = "thick (T)" if k % 2 == 1 else "groove (web)"
        print(f"  {k:2d}   {r:10.2f}   {w:14.2f}    {kind}")


def write_scad(template: Path, out_path: Path, params: dict) -> None:
    text = template.read_text(encoding="utf-8")
    assignments = {
        "material": f'"{params["material"]}"',
        "part": f'"{params["part"]}"',
        "lambda": f'{params["lambda"]:.3f}',
        "F": f'{params["focal"]:.3f}',
        "D": f'{params["diameter"]:.3f}',
        "rim": f'{params["rim_req"]:.3f}',
        "web": f'{params["web"]:.3f}',
    }
    for name, value in assignments.items():
        pattern = re.compile(rf"^{name}\s*=\s*[^;]+;", re.MULTILINE)
        text, count = pattern.subn(f"{name} = {value};", text, count=1)
        if count != 1:
            raise SystemExit(f"parameter line {name!r} not found in {template}")
    out_path.write_text(text, encoding="utf-8")


def find_openscad(explicit: str | None) -> str | None:
    if explicit:
        return explicit if Path(explicit).exists() or shutil.which(explicit) else None
    env = os.environ.get("OPENSCAD")
    if env and (Path(env).exists() or shutil.which(env)):
        return env
    for name in ("openscad", "openscad.exe", "OpenSCAD"):
        found = shutil.which(name)
        if found:
            return found
    # macOS app bundle fallback
    mac = Path("/Applications/OpenSCAD.app/Contents/MacOS/OpenSCAD")
    if mac.exists():
        return str(mac)
    return None


def render(scad_path: Path, out_stl: Path, openscad: str) -> bool:
    cmd = [openscad, "-o", str(out_stl), str(scad_path)]
    print("  $ " + " ".join(cmd))
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    except OSError as exc:
        print(f"  failed to start OpenSCAD: {exc}")
        return False
    if proc.returncode != 0:
        print(proc.stdout.strip())
        print(proc.stderr.strip(), file=sys.stderr)
        return False
    if not out_stl.exists():
        print("  OpenSCAD finished but STL was not created")
        return False
    print(f"  -> {out_stl} ({out_stl.stat().st_size / 1024.0:.0f} KiB)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--material", default="PP", choices=sorted(MATERIALS))
    ap.add_argument("--er", type=float, default=None,
                    help="override relative permittivity (default from material table)")
    ap.add_argument("--lambda", dest="lam", type=float, default=5.0,
                    help="wavelength in air, mm (5.0 @ 60 GHz)")
    ap.add_argument("--focal", "-F", type=float, default=90.0, help="focal length F, mm")
    ap.add_argument("--diameter", "-D", type=float, default=150.0, help="outer diameter, mm")
    ap.add_argument("--rim", type=float, default=3.0, help="minimum outer rim, mm")
    ap.add_argument("--web", type=float, default=2.0, help="thin zone thickness, mm")
    ap.add_argument("--part", default="all", choices=("all", "lens", "baffle"),
                    help="which solid to build in the generated .scad")
    ap.add_argument("--outdir", default=str(HERE / "out"), help="output directory")
    ap.add_argument("--render", action="store_true", help="invoke OpenSCAD to create STL")
    ap.add_argument("--openscad", default=None, help="path to openscad binary")
    args = ap.parse_args()

    d = design(args.material, args.lam, args.focal, args.diameter,
               args.rim, args.web, args.er)
    print_design(d)

    if not TEMPLATE.exists():
        print(f"template not found: {TEMPLATE}", file=sys.stderr)
        return 1

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"zone_plate_{args.material}_D{args.diameter:g}_F{args.focal:g}"

    params = {
        "material": args.material,
        "part": args.part,
        "lambda": args.lam,
        "focal": args.focal,
        "diameter": args.diameter,
        "rim_req": args.rim,
        "web": args.web,
    }

    scad_path = outdir / f"{stem}.scad"
    write_scad(TEMPLATE, scad_path, params)
    print(f"Wrote parametric OpenSCAD: {scad_path}")

    openscad = find_openscad(args.openscad)
    if not args.render:
        print("STL not rendered (add --render). Example:")
        print(f"  openscad -o {outdir / (stem + '.stl')} {scad_path}")
        return 0
    if openscad is None:
        print("OpenSCAD not found. Install it or pass --openscad /path/to/openscad.")
        print(f"Then run: openscad -o {outdir / (stem + '.stl')} {scad_path}")
        return 2

    ok = True
    parts = ("lens", "baffle", "all") if args.part == "all" else (args.part,)
    for p in parts:
        p_params = dict(params, part=p)
        p_scad = outdir / f"{stem}_{p}.scad"
        write_scad(TEMPLATE, p_scad, p_params)
        out_stl = outdir / f"{stem}_{p}.stl"
        print(f"Rendering {p}...")
        ok = render(p_scad, out_stl, openscad) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
