"""metric3d.py - Metric3D v2 (Hu et al. 2024), first-pass check (S-infer) with the public weights (torch.hub).

    python p4/metric3d.py --model metric3dv2_large   # metric3dv2_small metric3dv2_large
Test: 200 KITTI object images (KITTI_5k val list) with projected LiDAR points as metric depth. Metric: delta_1 (share of
pixels with max(p/g, g/p) < 1.25) of the metric prediction, NO scale alignment. Reference: the median LiDAR depth of
each image row over all test images (a scene prior). Pass: repeated output equal and delta_1 above the reference.
Note: KITTI is one of the data sets the authors train on, so this is a loading / correctness check, not generalisation.
"""
import argparse

import numpy as np
import torch
from PIL import Image

from p4common import DS, finish, gpu_note, guarded, make_run

NOTE = "Metric3D v2 (Hu et al. 2024), public ViT weights; KITTI overlaps the original training data"


def mmcv_shim():
    """the repository imports three helpers from the retired mmcv.utils; mmengine has the same functions"""
    import sys
    import types
    if "mmcv" not in sys.modules:
        import mmengine
        from mmengine.utils import get_git_hash
        from mmengine.utils.dl_utils import collect_env
        m, u = types.ModuleType("mmcv"), types.ModuleType("mmcv.utils")
        u.Config, u.DictAction, u.collect_env, u.get_git_hash = mmengine.Config, mmengine.DictAction, collect_env, get_git_hash
        m.utils = u
        sys.modules["mmcv"], sys.modules["mmcv.utils"] = m, u


def load(n):
    root = DS / "KITTI_Object" / "training"
    out = []
    for i in (DS / "KITTI_5k" / "ImageSets" / "val.txt").read_text().split():
        ip, vp, cp = root / "image_2" / f"{i}.png", root / "velodyne" / f"{i}.bin", root / "calib" / f"{i}.txt"
        if not (ip.exists() and vp.exists() and cp.exists()):
            continue
        c = {k: np.array([float(x) for x in v.split()]) for k, v in
             (ln.split(":", 1) for ln in cp.read_text().splitlines() if ":" in ln)}
        P, R, T = c["P2"].reshape(3, 4), np.eye(4), np.eye(4)
        R[:3, :3], T[:3] = c["R0_rect"].reshape(3, 3), c["Tr_velo_to_cam"].reshape(3, 4)
        im = np.asarray(Image.open(ip).convert("RGB"))
        p = np.fromfile(vp, np.float32).reshape(-1, 4)[:, :3]
        p = p[p[:, 0] > 1]
        uvw = P @ R @ T @ np.c_[p, np.ones(len(p))].T
        z = uvw[2]
        u, v = (uvw[0] / z).astype(int), (uvw[1] / z).astype(int)
        ok = (z > 1) & (z < 80) & (u >= 0) & (u < im.shape[1]) & (v >= 0) & (v < im.shape[0])
        out.append((im, P[0, 0], u[ok], v[ok], z[ok]))
        if len(out) == n:
            break
    if not out:
        raise RuntimeError("no KITTI frames found")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="metric3dv2_large", choices=["metric3dv2_small", "metric3dv2_large"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    run = make_run(f"depth4_{a.model}", "P4_DEPTH", "S-infer", a.max_min)

    size = a.model.split("_")[1]

    def go():
        mmcv_shim()
        net = torch.hub.load("yvanyin/metric3d", f"metric3d_vit_{size}", pretrain=True, trust_repo=True).cuda().eval()
        mean = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)
        HI, WI = 616, 1064

        def pred(im, fx):
            h, w = im.shape[:2]
            s = min(HI / h, WI / w)
            nh, nw = int(h * s), int(w * s)
            x = (torch.from_numpy(np.asarray(Image.fromarray(im).resize((nw, nh), Image.BILINEAR)).copy()).permute(2, 0, 1).float()
                 - mean) / std
            t, l_ = (HI - nh) // 2, (WI - nw) // 2
            q = torch.zeros(3, HI, WI)
            q[:, t:t + nh, l_:l_ + nw] = x
            with torch.no_grad():
                d = net.inference({"input": q[None].cuda()})[0].squeeze()[t:t + nh, l_:l_ + nw]
            d = torch.nn.functional.interpolate(d[None, None].float(), (h, w), mode="bilinear", align_corners=False)[0, 0]
            return (d * fx * s / 1000.0).clamp(0, 300).cpu().numpy()                 # canonical focal length 1000
        data = load(a.n)
        same = np.allclose(pred(*data[0][:2]), pred(*data[0][:2]), rtol=1e-3)
        rows = {}
        for _, _, _, v, z in data:
            for r in np.unique(v // 8):
                rows.setdefault(int(r), []).append(z[v // 8 == r])
        prior = {r: np.median(np.concatenate(x)) for r, x in rows.items()}
        d1, d0 = [], []
        for k, (im, fx, u, v, z) in enumerate(data):
            p = pred(im, fx)[v, u]
            b = np.array([prior[int(r)] for r in v // 8])
            d1.append(float((np.maximum(p / z, z / np.maximum(p, 1e-3)) < 1.25).mean()))
            d0.append(float((np.maximum(b / z, z / b) < 1.25).mean()))
            if k % 20 == 0:
                run.log(k, delta1=float(np.mean(d1)))
            if run.out_of_time():
                break
        val, ref = float(np.mean(d1)), float(np.mean(d0))
        ok = same and val > ref
        return finish(run, "pass" if ok else "fail", "stable, above the row-median prior" if ok else
                      ("repeated output differs" if not same else "not above the row-median prior"),
                      "delta_1 (metric, no alignment)", round(val, 4), round(ref, 4),
                      f"{NOTE}; ViT-{size}, {len(d1)} images{gpu_note()}")
    guarded(run, NOTE, go)


if __name__ == "__main__":
    main()
