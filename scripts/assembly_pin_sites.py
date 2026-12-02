"""Sample the two mating parts' shared cut, in assembly coordinates."""

import json
import os
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from pin_geometry import DIAMETER, PREFERRED_WALL, MIN_WALL

WORK = Path(os.environ["LABEL_WORK"])


def grid(region, step):
    if region.is_empty:
        return np.empty((0, 2))
    # Sample each island independently, including one point in narrow islands.
    samples = []
    for polygon in shapely.get_parts(region):
        x0, y0, x1, y1 = polygon.bounds
        x, y = np.meshgrid(np.arange(x0 + step / 3, x1, step),
                           np.arange(y0 + step / 3, y1, step))
        mask = shapely.contains_xy(polygon, x, y)
        samples.append(np.column_stack((x[mask], y[mask])))
        samples.append(np.array(polygon.representative_point().coords))
    return np.vstack(samples)


def target_sites(region, direction, targets, shared):
    if region.is_empty:
        return np.empty((0, 2))
    normal = np.array([-direction[1], direction[0]])
    x0, y0, x1, y1 = region.bounds
    across = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]]) @ normal
    points = []
    for t in targets:
        guide = LineString([t * direction + (across.min() - 1) * normal,
                            t * direction + (across.max() + 1) * normal])
        for part in shapely.get_parts(region.intersection(guide)):
            if part.geom_type != "LineString" or part.length <= 0:
                continue
            along = np.linspace(.015, .985, max(3, int(part.length) + 1))
            seed = shapely.get_coordinates(shapely.line_interpolate_point(part, along, normalized=True))
            points.extend(seed)
    coords = np.array(points).reshape(-1, 2)
    rim = shapely.distance(shapely.points(coords), shared.boundary)
    return coords[np.argsort(-rim, kind="stable")]


def main():
    contacts = json.loads((WORK / "pin-contacts.json").read_text(encoding="utf-8"))
    for index, contact in enumerate(contacts):
        shared = shapely.union_all([Polygon(exterior, interiors)
                                   for exterior, *interiors in contact["rings"]])
        rectangle = np.array(shared.minimum_rotated_rectangle.exterior.coords)[:4]
        edges = np.roll(rectangle, -1, axis=0) - rectangle
        direction = edges[np.argmax(np.linalg.norm(edges, axis=1))]
        direction /= np.linalg.norm(direction)
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
        projection = rectangle @ direction
        low, high = projection.min(), projection.max()
        contact["along"] = direction.tolist()
        contact["length"] = float(high - low)
        contact["targets"] = [float(low + (high - low) * t) for t in (1 / 3, 2 / 3)]
        min_region = shared.buffer(-(DIAMETER / 2 + MIN_WALL + .008), quad_segs=32)
        normal_region = shared.buffer(-(DIAMETER / 2 + PREFERRED_WALL + .008), quad_segs=32)
        # The exact 3D probe supplies the clearance; these grids only propose centers.
        np.savez_compressed(WORK / f"pin-sites-{index}.npz",
                            normal=np.vstack((target_sites(normal_region, direction, contact["targets"], shared),
                                              grid(normal_region, .95))),
                            thin=np.vstack((target_sites(min_region, direction, contact["targets"], shared),
                                            grid(min_region, 1.25))),
                            dense=grid(min_region, .34))
    (WORK / "pin-contacts.json").write_text(json.dumps(contacts), encoding="utf-8")


if __name__ == "__main__":
    main()


