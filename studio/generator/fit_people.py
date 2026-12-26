"""Finds the head behind each made-up person's three pictures: Deep3D's first guess, then 68 marks in three views (FFHQ-UV's HIFI3D++ head model).
Usage: python fit_people.py folder id ...   (needs torch, torchvision, face_alignment) -> folder/fit/<id>.npz with the points of the head model, its marks and cameras"""
import os
import sys

import cv2
import numpy as np
import scipy.io
import torch
import torchvision

HOME = sys.argv[1]; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4))); SIDES = ("left", "front", "right")


def network():
    s = torch.load(os.path.join(HOME, "deep3d.pth"), map_location="cpu", weights_only=True)["net_recon"]; net = torchvision.models.resnet50(weights=None); net.fc = torch.nn.Identity()
    net.load_state_dict({k[9:]: v for k, v in s.items() if k.startswith("backbone.")}, strict=True); net.eval(); last = [(s["final_layers.%s.weight" % n][..., 0, 0], s["final_layers.%s.bias" % n]) for n in ("0", "1.0", "2", "3", "4", "5", "6")]
    def run(x):
        with torch.no_grad():
            f = net(x)
            return [torch.relu(f @ w.T + b) if i == 1 else f @ w.T + b for i, (w, b) in enumerate(last)]
    return run


def five(l):
    return np.stack([l[[37, 40]].mean(0), l[[43, 46]].mean(0), l[30], l[48], l[54]])


def turn(a):
    x, y, z = a; o, i = torch.zeros(()), torch.ones(())
    X = torch.stack([i, o, o, o, torch.cos(x), -torch.sin(x), o, torch.sin(x), torch.cos(x)]).reshape(3, 3); Y = torch.stack([torch.cos(y), o, torch.sin(y), o, i, o, -torch.sin(y), o, torch.cos(y)]).reshape(3, 3); Z = torch.stack([torch.cos(z), -torch.sin(z), o, torch.sin(z), torch.cos(z), o, o, o, i]).reshape(3, 3)
    return Z @ Y @ X


def main():
    import face_alignment
    marks = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cpu", flip_input=True, face_detector="sfd", compile=False) if "compile" in face_alignment.FaceAlignment.__init__.__code__.co_varnames else face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cpu", flip_input=True, face_detector="sfd")
    M = scipy.io.loadmat(os.path.join(HOME, "topo.mat")); mean = M["meanshape"].reshape(-1, 3).astype("f4"); mean = mean - mean.mean(0); key = M["keypoints"][0].astype(int) - 1; net = network()
    on = np.concatenate([key * 3 + e for e in range(3)]).reshape(3, 68).T.reshape(-1); I = torch.tensor(M["idBase"][on]); E = torch.tensor(M["exBase"][on]); m68 = torch.tensor(mean[key]); os.makedirs(os.path.join(HOME, "fit"), exist_ok=True)
    for who in sys.argv[2:]:
        who = "%06d" % int(who); pic, L = {}, {}
        for s in SIDES:
            pic[s] = cv2.imread(os.path.join(HOME, "img", "%s_%s.png" % (who, s)))[..., ::-1].copy(); L[s] = marks.get_landmarks(pic[s])[0].astype("f4")
        # Deep3D on the front picture, cut as it was taught
        l = five(L["front"]); X = five(mean[key]); A = np.zeros((10, 8)); A[0::2, :3] = X; A[0::2, 3] = 1; A[1::2, 4:7] = X; A[1::2, 7] = 1; b = l.copy(); b[:, 1] = 1023 - b[:, 1]; k = np.linalg.lstsq(A, b.reshape(-1), rcond=None)[0]
        scale = 102. / ((np.linalg.norm(k[:3]) + np.linalg.norm(k[4:7])) / 2); cx, cy = k[3], 1023 - k[7]; T = np.array([[scale, 0, 112 - cx * scale], [0, scale, 112 - cy * scale]]); small = cv2.warpAffine(cv2.GaussianBlur(pic["front"], (0, 0), max(.5 / scale - .5, .1)), T, (224, 224), flags=cv2.INTER_LINEAR)
        r = net(torch.tensor(small.astype("f4") / 255).permute(2, 0, 1)[None]); id0, ex0 = r[0][0], r[1][0]
        # marks in three views
        ident = id0.clone().requires_grad_(True); ex = {s: (ex0 * .5).clone().requires_grad_(True) for s in SIDES}; ang = {s: torch.tensor([0., {"left": .5, "front": 0., "right": -.5}[s] if L[s][30, 0] else 0., 0.], requires_grad=True) for s in SIDES}
        span = float(np.linalg.norm(five(mean[key])[0] - five(mean[key])[1])); f = torch.tensor(8.0, requires_grad=True); away = 10.0; tr = {}
        for s in SIDES:
            e = five(L[s]); g = e.mean(0); side = np.sign(L[s][30, 0] - (L[s][0, 0] + L[s][16, 0]) / 2); ang[s] = torch.tensor([0., .45 * side if s != "front" else 0., 0.], requires_grad=True); tr[s] = torch.tensor([(g[0] - 512) / 512 * away / 8, -(g[1] - 512) / 512 * away / 8, 0.], requires_grad=True)
        wt = torch.ones(68); wt[:17] = .9; wt[27:36] = 2; wt[36:48] = 2.5; wt[48:68] = 1.5; side_wt = wt.clone(); side_wt[:17] = 0
        o = torch.optim.Adam([dict(params=[ident], lr=.03), dict(params=list(ex.values()), lr=.03), dict(params=list(ang.values()) + list(tr.values()), lr=.02), dict(params=[f], lr=.03)])
        for it in range(700):
            if it in (400, 600):
                for q in o.param_groups:
                    q["lr"] *= .35
            loss = 0
            for s in SIDES:
                S = m68 + (I @ ident + E @ ex[s]).reshape(68, 3); P = S @ turn(ang[s]).T + tr[s]; z = away - P[:, 2]; u = torch.stack([512 + 512 * f * P[:, 0] / z, 512 - 512 * f * P[:, 1] / z], 1); d = (u - torch.tensor(L[s])) / 10; loss = loss + ((wt if s == "front" else side_wt) * torch.sqrt((d ** 2).sum(1) + .01)).mean()
            full = loss + .0016 * ((ident - id0) ** 2).sum() + .0005 * (ident ** 2).sum() + .01 * sum((x ** 2).sum() for x in ex.values()) + 2 * (f - 8.0) ** 2 * .02
            o.zero_grad(); full.backward(); o.step()
        c = ident.detach().numpy(); shape = mean + (M["idBase"] @ c).reshape(-1, 3)
        np.savez(os.path.join(HOME, "fit", who), shape=shape.astype("f4"), id=c, id0=id0.numpy(), f=float(f), away=away, **{"ang_" + s: ang[s].detach().numpy() for s in SIDES}, **{"tr_" + s: tr[s].detach().numpy() for s in SIDES}, **{"ex_" + s: ex[s].detach().numpy() for s in SIDES}, **{"marks_" + s: L[s] for s in SIDES})
        print(who, "loss", round(float(loss), 2), "first", id0.norm().item().__round__(1), "end", np.linalg.norm(c).round(1), "f", round(float(f), 2), "turn", [round(float(ang[s][1]), 2) for s in SIDES], flush=True)


if __name__ == "__main__":
    main()
