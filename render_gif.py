
import argparse
import csv
import os
import time
import numpy as np

from obj_io import load_obj, orient_faces_outward_convex, vertex_normals
from renderer import render_scene


def read_timeline(path):
    with open(path, newline="") as fh:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pyramid", default="pyramid.obj")
    ap.add_argument("--terrain", default="terrain.obj")
    ap.add_argument("--timeline", default="timeline.csv")
    ap.add_argument("--out", default="scene.gif")
    ap.add_argument("--width", type=int, default=560)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--scale", type=float, default=4.0, help="масштаб пирамиды")
    ap.add_argument("--ms", type=int, default=100, help="длительность кадра, мс")
    ap.add_argument("--save-frames", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="только первые N кадров (для проверки)")
    args = ap.parse_args()

    pyr_V, pyr_F = load_obj(args.pyramid)
    pyr_F = orient_faces_outward_convex(pyr_V, pyr_F)
    terr_V, terr_F = load_obj(args.terrain)
    terr_N = vertex_normals(terr_V, terr_F)
    rows = read_timeline(args.timeline)
    if args.limit:
        rows = rows[: args.limit]

    if args.save_frames:
        os.makedirs("frames", exist_ok=True)
    frames = []
    t0 = time.time()
    for k, row in enumerate(rows):
        img = render_scene(args.width, args.height, pyr_V, pyr_F, terr_V, terr_F, terr_N,
                           row, pyramid_scale=args.scale)
        frames.append(img)
        if args.save_frames:
            img.save(f"frames/frame_{k:03d}.png")
        print(f"кадр {k + 1}/{len(rows)}  ({time.time() - t0:.1f} c)", flush=True)

    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                   duration=args.ms, loop=0, optimize=True)
    print(f"Готово: {args.out}")


if __name__ == "__main__":
    main()
