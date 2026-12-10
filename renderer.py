
import numpy as np
from PIL import Image, ImageDraw


# ----------------------------------------------------------------- матрицы поворота
def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_to_matrix(yaw, pitch, roll):
    """Углы в ГРАДУСАХ -> матрица поворота R = Ry(yaw) · Rx(pitch) · Rz(roll)."""
    return rot_y(np.radians(yaw)) @ rot_x(np.radians(pitch)) @ rot_z(np.radians(roll))


def model_to_world(V, center, yaw, pitch, roll, scale=1.0):
    R = euler_to_matrix(yaw, pitch, roll)
    return (V * scale) @ R.T + np.asarray(center), R


def world_to_camera(P, cam_pos, cam_yaw, cam_pitch, cam_roll):
    """Мир -> система камеры (x вправо, y вверх, камера смотрит вдоль -Z)."""
    Rc = euler_to_matrix(cam_yaw, cam_pitch, cam_roll)
    return (P - np.asarray(cam_pos)) @ Rc, Rc


# ----------------------------------------------------------------- отсечение
def clip_near(tri_cam, tri_attr, near):
    """Отсекает один треугольник плоскостью z = -near (оставляем z < -near).
    Возвращает список треугольников (cam, attr) — 0, 1 или 2 штуки."""
    pts = [(tri_cam[k], tri_attr[k]) for k in range(3)]
    out = []
    for k in range(3):
        (p1, a1), (p2, a2) = pts[k], pts[(k + 1) % 3]
        d1, d2 = -p1[2] - near, -p2[2] - near   # >0 — внутри
        if d1 >= 0:
            out.append((p1, a1))
        if (d1 >= 0) != (d2 >= 0):
            t = d1 / (d1 - d2)
            out.append((p1 + t * (p2 - p1), a1 + t * (a2 - a1)))
    res = []
    for k in range(1, len(out) - 1):
        res.append((np.array([out[0][0], out[k][0], out[k + 1][0]]),
                    np.array([out[0][1], out[k][1], out[k + 1][1]])))
    return res


class Rasterizer:
    """G-буфер: для каждого пикселя храним 1/w (глубина) и атрибуты (мир. координаты, нормаль, id)."""

    def __init__(self, W, H, fov_deg=60.0, near=0.3, n_attr=7):
        self.W, self.H, self.near = W, H, near
        self.f = 1.0 / np.tan(np.radians(fov_deg) / 2)
        self.aspect = W / H
        self.invw = np.zeros((H, W))
        self.attr = np.zeros((H, W, n_attr))
        self.xs = np.arange(W) + 0.5
        self.ys = np.arange(H) + 0.5

    def project(self, c):
        w = -c[..., 2]
        sx = (c[..., 0] * self.f / self.aspect / w * 0.5 + 0.5) * self.W
        sy = (0.5 - c[..., 1] * self.f / w * 0.5) * self.H
        return sx, sy, 1.0 / w

    def draw(self, cam_tris, attrs):
        """cam_tris: (n,3,3) в системе камеры; attrs: (n,3,K) атрибуты вершин."""
        inside = (-cam_tris[:, :, 2] > self.near).all(axis=1)
        tris = [(cam_tris[i], attrs[i]) for i in np.nonzero(inside)[0]]
        for i in np.nonzero(~inside)[0]:
            if (-cam_tris[i][:, 2] > self.near).any():
                tris.extend(clip_near(cam_tris[i], attrs[i], self.near))
        for c, a in tris:
            self._raster_triangle(c, a)

    def _raster_triangle(self, c, a):
        sx, sy, iw = self.project(c)
        x0, x1, x2 = sx
        y0, y1, y2 = sy
        minx = max(int(np.floor(sx.min())), 0)
        maxx = min(int(np.ceil(sx.max())), self.W)
        miny = max(int(np.floor(sy.min())), 0)
        maxy = min(int(np.ceil(sy.max())), self.H)
        if minx >= maxx or miny >= maxy:
            return
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-9:
            return
        px = self.xs[minx:maxx][None, :]
        py = self.ys[miny:maxy][:, None]
        l0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area
        l1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area
        l2 = 1.0 - l0 - l1
        eps = -1e-7
        inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
        invw = l0 * iw[0] + l1 * iw[1] + l2 * iw[2]       
        zb = self.invw[miny:maxy, minx:maxx]
        ok = inside & (invw > zb)                         
        if not ok.any():
            return
        b0, b1, b2, d = l0[ok] * iw[0], l1[ok] * iw[1], l2[ok] * iw[2], invw[ok]
        val = (b0[:, None] * a[0] + b1[:, None] * a[1] + b2[:, None] * a[2]) / d[:, None]
        zb[ok] = d
        self.attr[miny:maxy, minx:maxx][ok] = val


class ShadowMap:
    """Ортографическая карта глубины со стороны источника света.
    В неё рисуется только летающая пирамида (она отбрасывает тень на землю)."""

    def __init__(self, light_pos, center, radius, size=512):
        self.size, self.radius, self.center = size, radius, np.asarray(center, float)
        f = self.center - np.asarray(light_pos, float)
        self.f = f / np.linalg.norm(f)
        up = np.array([0.0, 1.0, 0.0])
        self.r = np.cross(self.f, up)
        self.r /= np.linalg.norm(self.r)
        self.u = np.cross(self.r, self.f)
        self.depth = np.full((size, size), np.inf)

    def to_light(self, P):
        d = P - self.center
        u, v, z = d @ self.r, d @ self.u, d @ self.f
        ix = (u / self.radius * 0.5 + 0.5) * self.size
        iy = (0.5 - v / self.radius * 0.5) * self.size
        return ix, iy, z

    def draw(self, P, F):
        ix, iy, z = self.to_light(P)
        S = self.size
        xs = np.arange(S) + 0.5
        for a, b, c in F:
            X, Y, Z = ix[[a, b, c]], iy[[a, b, c]], z[[a, b, c]]
            minx, maxx = max(int(X.min()), 0), min(int(np.ceil(X.max())), S)
            miny, maxy = max(int(Y.min()), 0), min(int(np.ceil(Y.max())), S)
            if minx >= maxx or miny >= maxy:
                continue
            area = (X[1] - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (Y[1] - Y[0])
            if abs(area) < 1e-9:
                continue
            px, py = xs[minx:maxx][None, :], xs[miny:maxy][:, None]
            l0 = ((X[1] - px) * (Y[2] - py) - (X[2] - px) * (Y[1] - py)) / area
            l1 = ((X[2] - px) * (Y[0] - py) - (X[0] - px) * (Y[2] - py)) / area
            l2 = 1 - l0 - l1
            m = (l0 >= -1e-7) & (l1 >= -1e-7) & (l2 >= -1e-7)
            zz = l0 * Z[0] + l1 * Z[1] + l2 * Z[2]
            db = self.depth[miny:maxy, minx:maxx]
            ok = m & (zz < db)
            db[ok] = zz[ok]

    def shadow_factor(self, P, bias=0.15):
        """1 — освещено, 0 — в тени. Мягкие края: усреднение 3x3 (PCF)."""
        ix, iy, z = self.to_light(P)
        S = self.size
        ix, iy = ix.astype(int), iy.astype(int)
        inb = (ix >= 1) & (ix < S - 1) & (iy >= 1) & (iy < S - 1)
        lit = np.ones(len(P))
        if not inb.any():
            return lit
        ixb, iyb, zb = ix[inb], iy[inb], z[inb]
        acc = np.zeros(len(zb))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                acc += (zb - bias) <= self.depth[iyb + dy, ixb + dx]
        lit[inb] = acc / 9.0
        return lit


def _normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def sky_color(dirs, sun_dir, sun_elev):
    warm = np.clip(1.0 - sun_elev / 45.0, 0, 1)            
    horizon = np.array([0.86, 0.80, 0.70]) * (1 - warm) + np.array([0.98, 0.62, 0.40]) * warm
    zenith = np.array([0.22, 0.42, 0.78]) * (1 - 0.35 * warm)
    t = np.clip(dirs[..., 1], 0, 1)[..., None] ** 0.5
    col = horizon * (1 - t) + zenith * t
    cosang = np.clip((dirs * sun_dir).sum(-1), -1, 1)[..., None]
    col += 0.35 * np.clip((cosang - 0.985) / 0.015, 0, 1) ** 2 * np.array([1, 0.9, 0.6])   # свечение
    col = np.where(cosang > 0.9994, np.array([1.0, 0.97, 0.85]), col)                    # диск
    return np.clip(col, 0, 1), horizon


def shade(ras, cam_pos, Rc, light_pos, shadow, pyramid_center):
    H, W = ras.H, ras.W
    hit = ras.invw > 0
    P, N, mat = ras.attr[..., 0:3], ras.attr[..., 3:6], ras.attr[..., 6]

    xs = ((np.arange(W) + 0.5) / W * 2 - 1) * ras.aspect / ras.f
    ys = (1 - (np.arange(H) + 0.5) / H * 2) / ras.f
    gx, gy = np.meshgrid(xs, ys)
    rays_cam = np.stack([gx, gy, -np.ones_like(gx)], axis=-1)
    rays = _normalize(rays_cam @ Rc.T)

    light_pos = np.asarray(light_pos, float)
    sun_dir = _normalize(light_pos - np.array([0.0, 4.0, 0.0]))
    sun_elev = np.degrees(np.arcsin(sun_dir[1]))
    sky, horizon = sky_color(rays, sun_dir, sun_elev)

    img = sky.copy()
    ph, pw = np.nonzero(hit)
    p, n, m = P[hit], _normalize(N[hit]), mat[hit]

    L = _normalize(light_pos - p)
    V = _normalize(np.asarray(cam_pos) - p)
    ndl = np.clip((n * L).sum(-1), 0, 1)

    sand = np.array([0.86, 0.70, 0.46])
    x, z, y = p[:, 0], p[:, 2], p[:, 1]
    ripple = 0.96 + 0.04 * np.sin(2.3 * x + 0.8 * z + 2.5 * np.sin(0.35 * z))
    shade_h = np.clip(0.92 + 0.05 * y, 0.8, 1.15)
    alb_ground = sand[None, :] * (ripple * shade_h)[:, None]
    alb_pyr = np.tile(np.array([0.74, 0.36, 0.26]), (len(p), 1))
    is_pyr = m > 0.5
    albedo = np.where(is_pyr[:, None], alb_pyr, alb_ground)

    sh = np.ones(len(p))
    ground = ~is_pyr
    if ground.any():
        sh[ground] = shadow.shadow_factor(p[ground])

    sun_col = np.array([1.0, 0.62, 0.38]) * np.clip(1 - sun_elev / 40, 0, 1)[()] \
        + np.array([1.0, 0.96, 0.88]) * np.clip(sun_elev / 40, 0, 1)
    sun_col = np.clip(sun_col, 0, 1)
    sky_amb = 0.34 + 0.10 * np.clip(sun_elev / 60, 0, 1)
    amb = sky_amb * (0.6 + 0.4 * n[:, 1:2]) * np.array([0.8, 0.9, 1.0])

    diffuse = (ndl * sh)[:, None] * sun_col[None, :]
    Hh = _normalize(L + V)
    spec = (np.clip((n * Hh).sum(-1), 0, 1) ** 40) * 0.45 * sh * (ndl > 0)
    spec = spec * is_pyr
    col = albedo * (amb + 1.0 * diffuse) + spec[:, None] * sun_col[None, :]

    dist = np.linalg.norm(p - np.asarray(cam_pos), axis=-1)
    fog = np.clip((dist - 35) / 70, 0, 1)[:, None] ** 1.2
    col = col * (1 - fog) + horizon[None, :] * fog

    img[ph, pw] = col
    return np.clip(img, 0, 1)


def render_scene(W, H, pyr_V, pyr_F, terr_V, terr_F, terr_N, row, pyramid_scale=4.0,
                 fov=60.0):
    center = [row["cx"], row["cy"], row["cz"]]
    cam_pos = [row["ox"], row["oy"], row["oz"]]
    light_pos = [row["lx"], row["ly"], row["lz"]]

    pyr_W, R_obj = model_to_world(pyr_V, center, row["yaw"], row["pitch"], row["roll"],
                                  pyramid_scale)
    # нормали граней пирамиды (плоское затенение) — поворачиваем той же матрицей
    a, b, c = pyr_W[pyr_F[:, 0]], pyr_W[pyr_F[:, 1]], pyr_W[pyr_F[:, 2]]
    fn = _normalize(np.cross(b - a, c - a))

    # 2) карта теней от пирамиды
    shadow = ShadowMap(light_pos, center, radius=pyramid_scale * 1.9)
    shadow.draw(pyr_W, pyr_F)

    # 3) камера
    ras = Rasterizer(W, H, fov_deg=fov)
    terr_cam, Rc = world_to_camera(terr_V, cam_pos, row["cam_yaw"], row["cam_pitch"],
                                   row["cam_roll"])
    pyr_cam, _ = world_to_camera(pyr_W, cam_pos, row["cam_yaw"], row["cam_pitch"],
                                 row["cam_roll"])

    # 4) отсечение нелицевых граней (в мировой системе: нормаль · (камера - центр грани) > 0)
    def visible(Vw, F, normals):
        cen = Vw[F].mean(axis=1)
        return ((normals * (np.asarray(cam_pos) - cen)).sum(-1)) > 0

    # --- земля
    tn = _normalize(np.cross(terr_V[terr_F[:, 1]] - terr_V[terr_F[:, 0]],
                             terr_V[terr_F[:, 2]] - terr_V[terr_F[:, 0]]))
    vis_t = visible(terr_V, terr_F, tn)
    F_t = terr_F[vis_t]
    attrs_t = np.concatenate([terr_V[F_t], terr_N[F_t], np.zeros(F_t.shape + (1,))[..., :1]],
                             axis=2)
    ras.draw(terr_cam[F_t], attrs_t)

    # --- пирамида (плоское затенение: нормаль одна на грань)
    vis_p = visible(pyr_W, pyr_F, fn)
    F_p = pyr_F[vis_p]
    fn_p = fn[vis_p]
    attrs_p = np.concatenate([pyr_W[F_p], np.repeat(fn_p[:, None, :], 3, axis=1),
                              np.ones(F_p.shape + (1,))[..., :1]], axis=2)
    ras.draw(pyr_cam[F_p], attrs_p)

    # 5) освещение
    img = shade(ras, cam_pos, Rc, light_pos, shadow, center)
    pil = Image.fromarray((img * 255).astype(np.uint8))

    # подпись с параметрами кадра
    d = ImageDraw.Draw(pil)
    txt = (f"frame {int(row['i']):02d}  t={row['t']:.2f}s\n"
           f"object: c=({row['cx']:.1f},{row['cy']:.1f},{row['cz']:.1f}) "
           f"ypr=({row['yaw']:.0f},{row['pitch']:.0f},{row['roll']:.0f})\n"
           f"light: ({row['lx']:.0f},{row['ly']:.0f},{row['lz']:.0f})\n"
           f"cam: ({row['ox']:.0f},{row['oy']:.0f},{row['oz']:.0f}) "
           f"ypr=({row['cam_yaw']:.0f},{row['cam_pitch']:.0f},{row['cam_roll']:.0f})")
    d.rectangle([0, 0, 330, 50], fill=(0, 0, 0))
    d.text((4, 2), txt, fill=(255, 255, 255))
    return pil
