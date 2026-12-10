
import argparse
import numpy as np
from obj_io import save_obj, face_normals


def height(x, z, rng_phase):
    p = rng_phase
    h = (
        1.6 * np.sin(0.09 * x + 0.5 * np.sin(0.05 * z) + p[0])
        + 1.1 * np.sin(0.13 * z + 0.7 * np.sin(0.07 * x) + p[1])
        + 0.6 * np.sin(0.27 * x + 0.21 * z + p[2])
        + 0.25 * np.sin(0.61 * x - 0.47 * z + p[3])
    )
    return h + 2.0  


def build_terrain(size=60.0, cells=80, seed=7):
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, 4)
    xs = np.linspace(-size, size, cells + 1)
    zs = np.linspace(-size, size, cells + 1)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    Y = height(X, Z, phase)
    Y += rng.normal(0, 0.05, Y.shape)

    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    idx = lambda i, j: i * (cells + 1) + j
    F = []
    for i in range(cells):
        for j in range(cells):
            a, b = idx(i, j), idx(i + 1, j)
            c, d = idx(i + 1, j + 1), idx(i, j + 1)
            F.append([a, d, b]) 
            F.append([b, d, c])
    F = np.array(F, dtype=int)
    n = face_normals(V, F)
    flip = n[:, 1] < 0
    F[flip] = F[flip][:, ::-1]
    return V, F


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="terrain.obj")
    ap.add_argument("--size", type=float, default=60.0, help="половина стороны, ед.")
    ap.add_argument("--cells", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    V, F = build_terrain(args.size, args.cells, args.seed)
    save_obj(args.out, V, F, "desert terrain (heightfield)")
    print(f"{args.out}: {len(V)} вершин, {len(F)} треугольников, "
          f"высота {V[:,1].min():.2f}..{V[:,1].max():.2f}")
