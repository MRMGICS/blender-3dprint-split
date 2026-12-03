# blender-3dprint-split

Headless **Blender 4.5+/5.x** agent skill for splitting oversized millimeter `.stl` models to printer build volumes with embossed inner part/neighbor numbers, multi-object `.3mf` assembly export, printable A4 assembly drawings, and optional wood-dowel blind bores.

> **Current Status**: STL splitting, inner part/neighbor embossing, `.3mf` export, 300 dpi A4 assembly diagrams, and parameterized wood-dowel blind bores (`Ø8.1 × 16.5 mm` default) are working and verified. Pass `--no-wood-dowels` to `assembly.py` if you want numbered `.3mf` output without dowel bores.

## Core Capabilities

- **Build-Volume Splitting (`run.py`, `split.py`, `verify.py`, `preview.py`)**: Splits closed millimeter STLs via Blender `MANIFOLD` Booleans to fit the configured workshop fleet (**14 × Bambu Lab A1 `250×250×220 mm` primary + 16 × Bambu Lab P2S `250×250×245 mm` secondary** by default, customizable via `--primary` / `--secondary` / `--primary-only` with optional `*COUNT`). Cuts prioritize A1's 220 mm height while keeping pieces that would otherwise leave tiny offcuts on P2S, and reports proportional 14:16 dispatch counts across all 30 printers. Verifies manifoldness, part count, zero overlap, volume conservation, and rotated bounding boxes, producing an exploded `.stl`, preview `.png`, and `--report` `.json`.
- **Embossed Assembly & A4 Diagrams (`assembly.py`, `assembly_labels.py`, `assembly_neighbors.py`, `assembly_3mf.py`, `assembly_map.py`, `assembly_contacts.py`, `assembly_verify.py`)**: Places raised part IDs (with upward orientation arrows) and seam neighbor IDs on interior cavity walls, packages named parts into a `.3mf` with `assets/bambu-a1-project-settings.json` (Bambu Lab A1 0.4 mm / PLA Basic starter preset), and renders 300 dpi landscape A4 monochrome assembly `.jpg` sheets.
- **Wood-Dowel Blind Bores (`assembly_pins.py`, `assembly_pin_sites.py`, `assembly_pin_report.py`, `assembly_pin_archive.py`, `pin_geometry.py`)**: Plans and subtracts coaxial blind bores (default `Ø8.1 mm × 16.5 mm` for `Ø8 × 30 mm` dowels, `≥ 35 mm` pair spacing; adjustable via `--pin-diameter` / `--pin-depth` / `--pin-min-wall` / `--dowel-size`) across overlapping cut faces, or retrofits an existing numbered `.3mf` via `--numbered` / `--labels`.

## Requirements

- **Blender 4.5+** (auto-discovered via `PATH`, Windows Registry, or `--blender`)
- Launcher Python packages:
  - Split preview & assembly: `numpy`, `Pillow`
  - A4 assembly maps: `reportlab`, `pypdf`, `pypdfium2`
  - Full assembly embossing & pin placement: `shapely`

## Quick CLI Usage

```powershell
# 1. Split a millimeter STL (outputs exploded STL, preview PNG, and parts JSON)
python scripts/run.py model.stl --output out/model-split.stl --report

# 2. Generate numbered 3MF, A4 assembly JPG(s), and verification reports
python scripts/assembly.py --source model.stl --split out/model-split.stl `
  --parts out/model-split.json --output out/model --report

# Optional: Numbered 3MF + A4 map without experimental wood-dowel bores
python scripts/assembly.py --source model.stl --split out/model-split.stl `
  --parts out/model-split.json --output out/model --no-wood-dowels --report
```

## Directory Structure

```text
blender-3dprint-split/
├── SKILL.md                              # Main skill workflow instructions
├── README.md                             # Quick usage & overview
├── LICENSE                               # MIT License
├── agents/
│   └── openai.yaml                       # Skill UI metadata
├── assets/
│   └── bambu-a1-project-settings.json    # Starter Bambu Lab A1 0.4mm/PLA preset for 3MF
├── references/
│   ├── assembly.md                       # Numbering, 3MF & A4 assembly map workflow
│   └── wood-dowels.md                    # Wood-dowel blind bore specification & checks
└── scripts/
    ├── run.py                            # CLI entrypoint for build-volume STL splitting
    ├── split.py                          # Blender MANIFOLD Boolean splitting engine
    ├── verify.py                         # Split mesh topology, volume & envelope checks
    ├── preview.py                        # Split preview PNG generator
    ├── assembly.py                       # CLI entrypoint for numbering, 3MF, A4 map & pins
    ├── assembly_contacts.py              # Seam contact overlap detection
    ├── assembly_labels.py                # Inner-wall part number embossing
    ├── assembly_neighbors.py             # Seam-adjacent part number embossing
    ├── assembly_3mf.py                   # Multi-object 3MF packager
    ├── assembly_map.py                   # 300 dpi A4 monochrome assembly diagram generator
    ├── assembly_verify.py                # Post-labeling / post-bore mesh verification
    ├── assembly_pins.py                  # Blender blind-bore subtraction (experimental)
    ├── assembly_pin_sites.py             # Dowel site placement & clearance checks
    ├── assembly_pin_report.py            # Dowel clearance & grouping report generator
    ├── assembly_pin_archive.py           # Existing numbered 3MF extract/repack helper
    └── pin_geometry.py                   # Shared dowel dimensions in millimeters
```
