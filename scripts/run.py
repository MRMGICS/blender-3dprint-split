import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SCRIPTS = Path(__file__).resolve().parent


def find_blender(explicit):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Blender executable not found: {path}")
        return str(path)
    on_path = shutil.which("blender")
    if on_path:
        return on_path
    if os.name == "nt":
        import winreg

        keys = (
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
            r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall",
        )
        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            for key in keys:
                try:
                    with winreg.OpenKey(hive, key) as parent:
                        for i in range(winreg.QueryInfoKey(parent)[0]):
                            try:
                                with winreg.OpenKey(parent, winreg.EnumKey(parent, i)) as app:
                                    display, _ = winreg.QueryValueEx(app, "DisplayName")
                                    if display.startswith("Blender"):
                                        directory, _ = winreg.QueryValueEx(app, "InstallLocation")
                                        path = Path(directory) / "blender.exe"
                                        if path.is_file():
                                            return str(path)
                            except OSError:
                                continue
                except OSError:
                    continue
        for root in (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs",
            Path(r"C:\Software"),
            Path(r"D:\Software"),
            Path("D:/"),
            Path(r"E:\Software"),
            Path("E:/"),
        ):
            if not str(root) or not root.is_dir():
                continue
            for candidate in sorted(root.glob("Blender*/blender.exe"), reverse=True):
                if candidate.is_file():
                    return str(candidate)
        shortcuts = []
        for base in (
            Path.home() / "Desktop",
            Path(os.environ.get("APPDATA", "")) / r"Microsoft\Windows\Start Menu\Programs",
            Path(os.environ.get("ProgramData", r"C:\ProgramData")) / r"Microsoft\Windows\Start Menu\Programs",
        ):
            if base.is_dir():
                shortcuts.extend(sorted(base.rglob("*Blender*.lnk"), reverse=True))
        if shortcuts:
            ps = (
                "$sh = New-Object -ComObject WScript.Shell; "
                + "; ".join(f"$s=$sh.CreateShortcut('{str(p).replace(chr(39), chr(39)*2)}'); $s.TargetPath" for p in shortcuts[:10])
            )
            res = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
            for line in res.stdout.splitlines():
                target = Path(line.strip())
                if not target.name:
                    continue
                exe = target.with_name("blender.exe") if target.name.lower() == "blender-launcher.exe" else target
                if exe.name.lower() == "blender.exe" and exe.is_file():
                    return str(exe)
    mac = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if mac.is_file():
        return str(mac)
    raise ValueError("Blender was not found. Pass the executable path with --blender.")


def machine(value):
    """Parse a name, three print-axis limits in millimeters, and optional *count."""
    name, sep, spec = value.partition("=")
    dims, _, count_raw = spec.partition("*")
    try:
        xyz = [float(d) for d in dims.lower().replace("×", "x").split("x")]
        count = int(count_raw) if count_raw else None
    except ValueError as err:
        raise argparse.ArgumentTypeError("Use NAME=250x250x220 or NAME=250x250x220*14 (mm)") from err
    if (not sep or not name.strip() or len(xyz) != 3
            or any(not math.isfinite(d) or d <= 0 for d in xyz)
            or (count is not None and count <= 0)):
        raise argparse.ArgumentTypeError("Use NAME=250x250x220[*COUNT] with positive limits")
    out = {"name": name.strip(), "xyz": xyz}
    if count is not None:
        out["count"] = count
    return out


def fleet_allocation(machines, parts):
    """Summarize fleet capacity and proportional dispatch across primary/secondary printers."""
    counts = {}
    for part in parts:
        counts[part["machine"]] = counts.get(part["machine"], 0) + 1
    primary = machines[0]
    secondary = machines[1] if len(machines) > 1 else None
    p_parts = counts.get(primary["name"], 0)
    s_parts = counts.get(secondary["name"], 0) if secondary else 0
    info = {
        "fleet": [{"name": m["name"], "xyz": m["xyz"], "count": m.get("count")} for m in machines],
        "primary_compatible": p_parts,
        "secondary_required": s_parts,
        "secondary_required_ids": [p["id"] for p in parts if secondary and p["machine"] == secondary["name"]],
    }
    if secondary and primary.get("count") and secondary.get("count"):
        c1, c2 = primary["count"], secondary["count"]
        total = len(parts)
        target_p = min(p_parts, round(total * c1 / (c1 + c2)))
        overflow = p_parts - target_p
        info["recommended_dispatch"] = {
            primary["name"]: target_p,
            secondary["name"]: s_parts + overflow,
            "compatible_shifted_to_secondary": overflow,
        }
    return info


def publish(pairs):
    """Publish only validated files, reserving each destination exclusively."""
    created = []
    try:
        for source, target in pairs:
            with target.open("xb") as dest:
                created.append(target)
                with source.open("rb") as src:
                    shutil.copyfileobj(src, dest)
    except OSError:
        for path in created:
            path.unlink()
        raise


def execute(args):
    source = args.input.expanduser().resolve()
    if source.suffix.lower() != ".stl" or not source.is_file():
        raise ValueError(f"Expected an existing STL: {source}")
    output = args.output.expanduser().resolve() if args.output else source.with_name(source.stem + "-拆解.stl")
    if output.suffix.lower() != ".stl" or output == source:
        raise ValueError("--output must be a different STL path")
    if not output.parent.is_dir():
        raise ValueError(f"Output directory not found: {output.parent}")
    files = [("exploded.stl", output)]
    if not args.stl_only:
        if any(importlib.util.find_spec(module) is None for module in ("numpy", "PIL")):
            raise ValueError("Preview needs NumPy and Pillow in the launcher Python. Use --stl-only for STL alone.")
        files.append(("preview.png", output.with_name(output.stem + "图.png")))
    if args.report:
        files.append(("parts.json", output.with_suffix(".json")))
    for _, target in files:
        if target.exists():
            raise ValueError(f"Output already exists: {target}. Choose another --output path.")

    blender = find_blender(args.blender)
    machines = [args.primary] if args.primary else [machine("A1=250x250x220*14")]
    if args.secondary:
        machines.append(args.secondary)
    elif not args.primary and not args.primary_only:
        machines.append(machine("P2S=250x250x245*16"))
    if len({m["name"] for m in machines}) != len(machines):
        raise ValueError("Use distinct printer names")
    if not math.isfinite(args.explode) or args.explode <= 0:
        raise ValueError("--explode must be a positive fraction")
    if not math.isfinite(args.min_part_span) or args.min_part_span < 0:
        raise ValueError("--min-part-span must be nonnegative")
    cfg = {"input": str(source), "machines": machines, "explode": args.explode,
           "min_part_span": args.min_part_span}

    with tempfile.TemporaryDirectory(prefix="codex-stl-split-") as path:
        work = Path(path)
        (work / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        env = dict(os.environ, STL_SPLIT_WORK=str(work), PYTHONUTF8="1")
        for script in ("split.py", "verify.py"):
            subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "2",
                            "--python", str(SCRIPTS / script)], env=env, check=True)
        if not args.stl_only:
            subprocess.run([sys.executable, str(SCRIPTS / "preview.py")], env=env, check=True)
        report = json.loads((work / "parts.json").read_text(encoding="utf-8"))
        report["verification"]["fleet_allocation"] = fleet_allocation(machines, report["parts"])
        (work / "parts.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        publish([(work / name, target) for name, target in files])
    print(json.dumps(report["verification"], ensure_ascii=True))
    for _, target in files:
        print(target)


def main():
    parser = argparse.ArgumentParser(description="Split a millimeter STL into independently printable sections in Blender.")
    parser.add_argument("input", type=Path, help="Input STL; coordinates are interpreted as millimeters")
    parser.add_argument("--output", type=Path, help="New STL path (default: INPUT-拆解.stl)")
    parser.add_argument("--blender", help="Blender executable path if auto-discovery fails")
    parser.add_argument("--primary", type=machine, help="Preferred printer as NAME=WIDTHxDEPTHxHEIGHT[*COUNT]")
    second = parser.add_mutually_exclusive_group()
    second.add_argument("--secondary", type=machine, help="Second printer as NAME=WIDTHxDEPTHxHEIGHT[*COUNT]")
    second.add_argument("--primary-only", action="store_true", help="Disable the default P2S when using the default A1")
    parser.add_argument("--min-part-span", type=float, default=0,
                        help="Preferred minimum longest edge in mm. Smaller pieces are flagged for review.")
    parser.add_argument("--explode", type=float, default=.16,
                        help="Fraction to spread part centers outward (default: 0.16)")
    parser.add_argument("--stl-only", action="store_true", help="Skip the PNG preview")
    parser.add_argument("--report", action="store_true", help="Also write per-part dimensions and orientation to JSON")
    args = parser.parse_args()
    try:
        execute(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        parser.exit(1, f"Split failed: {err}\n")


if __name__ == "__main__":
    main()
