import numpy as np


def load_obj(path):

    verts, faces = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            if parts[0] == "v":
                verts.append([float(x) for x in parts[1:4]])
            elif parts[0] == "f":
                idx = []
                for tok in parts[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
    return np.array(verts, dtype=float), np.array(faces, dtype=int)


def save_obj(path, V, F, comment="generated mesh"):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# {comment}\n")
        for x, y, z in V:
            fh.write(f"v {x:.5f} {y:.5f} {z:.5f}\n")
        for a, b, c in F:
            fh.write(f"f {a + 1} {b + 1} {c + 1}\n")


def face_normals(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-12)


def orient_faces_outward_convex(V, F):
    
    F = F.copy()
    centroid = V.mean(axis=0)
    n = face_normals(V, F)
    face_center = V[F].mean(axis=1)
    flip = np.einsum("ij,ij->i", n, face_center - centroid) < 0
    F[flip] = F[flip][:, ::-1]
    return F


def vertex_normals(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a) 
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], n)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(ln, 1e-12)
