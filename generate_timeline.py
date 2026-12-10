
import argparse
import csv
import numpy as np

COLUMNS = ["i", "t",
           "cx", "cy", "cz", "yaw", "pitch", "roll",
           "lx", "ly", "lz",
           "ox", "oy", "oz", "cam_yaw", "cam_pitch", "cam_roll"]


def look_angles(direction):
    d = direction / np.linalg.norm(direction)
    yaw = np.degrees(np.arctan2(-d[0], -d[2]))
    pitch = np.degrees(np.arcsin(np.clip(d[1], -1, 1)))
    return yaw, pitch


def build_timeline(n_frames=72, dt=0.25):
    rows = []
    for i in range(n_frames):
        t = i * dt
        s = i / n_frames            
        s_open = i / (n_frames - 1)  
        ang = 2 * np.pi * s

        cx = 14.0 * np.cos(ang)
        cz = 10.0 * np.sin(ang)
        cy = 13.0 + 1.5 * np.sin(2 * ang)
        yaw = 360.0 * s * 2            
        pitch = 14.0 * np.sin(ang * 2)
        roll = 10.0 * np.cos(ang * 3)

        elev = np.radians(32 + 38 * np.sin(np.pi * s_open))
        az = np.radians(140 + 150 * s_open)   
        R = 80.0
        lx = R * np.cos(elev) * np.cos(az)
        ly = R * np.sin(elev)
        lz = R * np.cos(elev) * np.sin(az)

        cam_az = np.radians(200 + 160 * s)   
        rad = 28.0 + 2.0 * np.sin(ang)
        ox = rad * np.cos(cam_az)
        oz = rad * np.sin(cam_az)
        oy = 15.0 + 3.0 * np.sin(ang + 1.0)
        target = 0.5 * np.array([cx, cy, cz]) + 0.5 * np.array([0.0, 6.0, 0.0])
        d = target - np.array([ox, oy, oz])
        cam_yaw, cam_pitch = look_angles(d)
        cam_roll = 3.0 * np.sin(ang * 2)    

        rows.append([i, t, cx, cy, cz, yaw % 360, pitch, roll,
                     lx, ly, lz, ox, oy, oz, cam_yaw, cam_pitch, cam_roll])
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="timeline.csv")
    ap.add_argument("--frames", type=int, default=72)
    ap.add_argument("--dt", type=float, default=0.25, help="шаг по времени, с")
    args = ap.parse_args()
    rows = build_timeline(args.frames, args.dt)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r[0]] + [f"{v:.4f}" for v in r[1:]])
    print(f"{args.out}: {len(rows)} отсчётов")
