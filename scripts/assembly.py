
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from run import find_blender, publish, SCRIPTS
from pin_geometry import PAIR_MIN_DISTANCE


def existing(path):
    result=path.expanduser().resolve()
    if not result.is_file():
        raise ValueError(f"File not found: {result}")
    return result


def assembly(args):
    split, report=existing(args.split),existing(args.parts)
    original=existing(args.source) if args.source and not args.map_only else None
    numbered=existing(args.numbered) if args.numbered else None
    labels=existing(args.labels) if args.labels else None
    pins=not args.map_only and not args.no_wood_dowels
    prefix=args.output.expanduser().resolve()
    if not prefix.parent.is_dir():
        raise ValueError(f"Output directory not found: {prefix.parent}")
    if not math.isfinite(args.front_azimuth) or not math.isfinite(args.large_part_mm) or args.large_part_mm<=0:
        raise ValueError("Provide a finite view angle and a positive large-part threshold")
    if not math.isfinite(args.dowel_min_spacing) or args.dowel_min_spacing < PAIR_MIN_DISTANCE:
        raise ValueError(f"Dowel center spacing must be at least {PAIR_MIN_DISTANCE:g} mm")
    font=args.font
    if font is None:
        default_font=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"arialbd.ttf"
        if default_font.is_file():
            font=default_font
    dependencies=["numpy","PIL","reportlab","pypdf","pypdfium2"]
    if not args.map_only:
        dependencies.append("shapely")
    missing=[m for m in dependencies if importlib.util.find_spec(m) is None]
    if missing:
        raise ValueError("Missing Python modules: "+", ".join(missing))
    if not args.map_only:
        blender=find_blender(args.blender)

    def target(suffix):
        return prefix.with_name(prefix.name+suffix)

    with tempfile.TemporaryDirectory(prefix="codex-assembly-") as directory:
        work=Path(directory)
        env=dict(os.environ,PYTHONUTF8="1",LABEL_WORK=str(work),LABEL_SPLIT=str(split),
                 LABEL_REPORT=str(report),LABEL_FRONT_AZIMUTH=str(args.front_azimuth),
                 LABEL_LARGE_PART_MM=str(args.large_part_mm), LABEL_WOOD_DOWELS="1" if pins else "0",
                 LABEL_PIN_SPACING=str(args.dowel_min_spacing))
        if font:
            env["LABEL_FONT"]=str(existing(font))
        if original:
            env["LABEL_SOURCE"]=str(original)
        if numbered:
            env.update(LABEL_NUMBERED=str(numbered), LABEL_NUMBERED_REPORT=str(labels))

        def run(script,labeled_mesh=False):
            runtime=([blender,"-b","--factory-startup","--python-exit-code","2","--python"]
                     if labeled_mesh else [sys.executable])
            subprocess.run([*runtime,str(SCRIPTS/script)],env=env,check=True)

        targets=["-装配编号图.jpg","-装配编号图-1.jpg","-装配编号图-2.jpg"] if not numbered else []
        model_suffix="-带接缝邻件号-木销孔.3mf" if pins else "-带接缝邻件号.3mf"
        pin_files=[("pin-map.png","-木销孔位图.png"),("pin-report.md","-木销验收与装配.md")]
        if not args.map_only:
            targets.append(model_suffix)
            if args.report:
                targets.append("-编号验收.json")
            if pins:
                targets.extend(suffix for _,suffix in pin_files)
        for suffix in targets:
            if target(suffix).exists():
                raise ValueError(f"Output already exists: {target(suffix)}")
        if not numbered:
            run("assembly_map.py")
        files=[]
        for image in sorted(work.glob("assembly*.jpg")):
            files.append((image,target("-装配编号图"+image.stem[len("assembly"):]+".jpg")))
        if not args.map_only:
            run("assembly_contacts.py")
            if numbered:
                env["LABEL_PIN_ARCHIVE_MODE"]="extract"
                run("assembly_pin_archive.py")
            else:
                run("assembly_labels.py",True)
                run("assembly_neighbors.py",True)
            if pins:
                run("assembly_pin_sites.py")
                run("assembly_pins.py",True)
            run("assembly_verify.py",True)
            if numbered:
                env["LABEL_PIN_ARCHIVE_MODE"]="pack"
                run("assembly_pin_archive.py")
            else:
                run("assembly_3mf.py")
            if pins:
                run("assembly_pin_report.py")
                files.extend((work/name,target(suffix)) for name,suffix in pin_files)
            rows=json.loads((work/"labels.json").read_text(encoding="utf-8"))
            missing_ids=[f'{r["id"]:03d}' for r in rows if r["label_mode"]=="unplaced"]
            large_unmarked=[f'{r["id"]:03d}' for r in rows if not r["adjacent_marks"] and
                            max(b-a for a,b in zip(r["lo"],r["hi"]))>=args.large_part_mm and r["known_adjacencies"]]
            mark_count=sum(len(r["adjacent_marks"]) for r in rows)
            print(f"{len(rows)-len(missing_ids)}/{len(rows)} inner part numbers; {mark_count} seam labels.")
            if missing_ids:
                print("Inner part numbers requiring manual placement: "+", ".join(missing_ids))
                if not args.allow_unplaced:
                    raise ValueError("Some inner part numbers cannot be placed safely. Inspect these parts or use --allow-unplaced for a review copy.")
            if large_unmarked:
                print("Large parts whose neighbors should be checked against the report: "+", ".join(large_unmarked))
            files.append((work/"assembly.3mf",target(model_suffix)))
            if args.report:
                files.append((work/"labels.json",target("-编号验收.json")))
        publish(files)
        for _,path in files:
            print(path)


def main():
    p=argparse.ArgumentParser(description="Create a printable numbered assembly set from a split STL and its --report JSON.")
    p.add_argument("--split",type=Path,required=True,help="Split STL as exported by run.py")
    p.add_argument("--parts",type=Path,required=True,help="Matching split --report JSON")
    p.add_argument("--source",type=Path,help="Original STL used to detect the inner walls")
    p.add_argument("--numbered",type=Path,help="Existing numbered 3MF to retrofit without relabeling")
    p.add_argument("--labels",type=Path,help="Matching numbered verification JSON for --numbered")
    p.add_argument("--output",type=Path,required=True,help="Output path prefix (without extension)")
    p.add_argument("--map-only",action="store_true",help="Generate only the black-and-white A4 JPG")
    p.add_argument("--no-wood-dowels",action="store_true",help="Keep the numbered 3MF without dowel bores")
    p.add_argument("--dowel-min-spacing",type=float,default=PAIR_MIN_DISTANCE,
                   help="Minimum center spacing for two wood dowels, in mm")
    p.add_argument("--blender")
    p.add_argument("--font",type=Path,help="Optional bold TrueType font")
    p.add_argument("--front-azimuth",type=float,default=225,help="Camera azimuth for the model's front side (degrees)")
    p.add_argument("--large-part-mm",type=float,default=137,help="Longest edge threshold for seam labels (mm)")
    p.add_argument("--allow-unplaced",action="store_true",help="Permit a review 3MF when some parts lack a safe inner label")
    p.add_argument("--report",action="store_true",help="Also output the actual labels and measured seam adjacency as JSON")
    args=p.parse_args()
    if args.numbered and (not args.labels or args.source or args.map_only or args.no_wood_dowels):
        p.error("--numbered requires --labels and uses the wood dowel retrofit mode")
    if args.labels and not args.numbered:
        p.error("--labels requires --numbered")
    if not args.map_only and not (args.numbered or args.source):
        p.error("--source is required when engraving part geometry")
    try:
        assembly(args)
    except (ValueError,OSError,subprocess.CalledProcessError) as exc:
        p.exit(1,f"Assembly failed: {exc}\n")


if __name__=="__main__":
    main()

