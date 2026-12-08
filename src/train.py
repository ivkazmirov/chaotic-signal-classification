"""Train all networks of the study. Finished models are skipped, so an interrupted run can be restarted.

Usage:  python train.py               (all runs)
        python train.py --only gru    (only runs whose tag contains "gru")
        python train.py --fast        (quick check: 2 epochs on small sets)
        python train.py --list        (print the plan)
"""
import argparse
import json
import os
import time

import numpy as np

import common as cm
from common import C, P
import datasets as ds

K_ALL = ds.K_ALL


def run(arch, new_ic, k, noise, n=ds.N_MAIN, seed=0, mixup=None):
    mixup = (arch == "resnet") if mixup is None else mixup
    tag = f"{arch}_{ds.ic_name(new_ic)}_k{k}_{noise}_n{n}_s{seed}" + ("" if mixup or arch != "resnet" else "_nomix")
    return dict(tag=tag, arch=arch, new_ic=new_ic, k=k, noise=noise, n=n, seed=seed, mixup=mixup)


RUNS = []
for k in K_ALL:
    for arch in ("gru", "cnn1d"):
        for s in ((0, 1, 2) if k in (0, 10) else (0,)):
            RUNS.append(run(arch, True, k, "awgn", seed=s))
        RUNS.append(run(arch, True, k, "complex"))
RUNS += [run("resnet", True, 0, "awgn"), run("resnet", True, 20, "awgn"),
         run("resnet", True, 20, "awgn", mixup=False), run("resnet", False, 20, "awgn")]
RUNS += [run("cnn1d", False, 20, "awgn"), run("gru", False, 0, "awgn"), run("gru", False, 5, "awgn"),
         run("gru", False, 20, "complex"), run("cnn1d", False, 20, "complex")]
for noise in ("awgn", "complex"):
    for k in K_ALL:
        for arch in ("gru", "cnn1d"):
            r_ = run(arch, False, k, noise)
            if r_["tag"] not in {x["tag"] for x in RUNS}:
                RUNS.append(r_)

LR = {"resnet": 2e-3, "cnn1d": 1e-3, "gru": 1e-3}
WARMUP, LR_MIN, MIX_A, SMOOTH = 5, 1e-5, 0.2, 0.05


def model_path(tag):
    return P(f"model_{tag}.pth")


def train_one(r):
    import torch
    import torch.nn as nn
    if os.path.exists(model_path(r["tag"])):
        return
    dev = cm.device()
    R, y, _ = ds.load_train(r["new_ic"], r["k"], r["noise"], r["n"])
    X = torch.from_numpy(cm.to_spec(R) if r["arch"] == "resnet" else np.asarray(R, np.float16)).unsqueeze(1)
    Y = torch.from_numpy(y.astype(np.int64))
    perm = cm.rng_for("split", r["tag"].rsplit("_s", 1)[0]).permutation(len(Y))
    cut = int(0.85 * len(Y))
    tr, va = torch.from_numpy(perm[:cut]), torch.from_numpy(perm[cut:])
    ld = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X[tr], Y[tr]),
                                     batch_size=C["batch"], shuffle=True, drop_last=True,
                                     pin_memory=dev.type == "cuda")
    vl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X[va], Y[va]), batch_size=1024)
    trs = tr[:5000]
    tl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X[trs], Y[trs]), batch_size=1024)

    torch.manual_seed(cm.MASTER_SEED + r["seed"])
    model = cm.ARCHS[r["arch"]](C["n_classes"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR[r["arch"]], weight_decay=0.01)
    crit = nn.CrossEntropyLoss(label_smoothing=SMOOTH if r["mixup"] else 0.0)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    mix_rng = cm.rng_for("mixup", r["tag"])
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n{r['tag']}: {n_par:.2f} млн параметрів, {len(tr)} навч. / {len(va)} вал., {dev}", flush=True)

    best, bad, hist = -1.0, 0, []
    for ep in range(C["epochs"]):
        t0 = time.time()
        lr_max = LR[r["arch"]]
        if ep < WARMUP:
            lr = lr_max * (ep + 1) / WARMUP
        else:
            t = (ep - WARMUP) / max(1, C["epochs"] - WARMUP)
            lr = LR_MIN + 0.5 * (lr_max - LR_MIN) * (1 + np.cos(np.pi * t))
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        tot, nb = 0.0, 0
        for xb, yb in ld:
            xb, yb = xb.to(dev, non_blocking=True).float(), yb.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                if r["mixup"]:
                    lam = float(mix_rng.beta(MIX_A, MIX_A))
                    idx = torch.randperm(xb.size(0), device=dev)
                    out = model(lam * xb + (1 - lam) * xb[idx])
                    loss = lam * crit(out, yb) + (1 - lam) * crit(out, yb[idx])
                else:
                    loss = crit(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            nb += 1
        model.eval()
        corr = 0
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            for xb, yb in vl:
                corr += (model(xb.to(dev).float()).argmax(1).cpu() == yb).sum().item()
        va_acc = corr / len(va)
        corr = 0
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            for xb, yb in tl:
                corr += (model(xb.to(dev).float()).argmax(1).cpu() == yb).sum().item()
        tr_acc = corr / len(trs)
        hist.append(dict(epoch=ep + 1, loss=tot / max(nb, 1), train_acc=tr_acc, val_acc=va_acc, lr=lr))
        mark = ""
        if va_acc > best:
            best, bad, mark = va_acc, 0, " ✓"
            torch.save(model.state_dict(), model_path(r["tag"]) + ".tmp")
        else:
            bad += 1
        print(f"  ep {ep + 1:3d} | loss {tot / max(nb, 1):.4f} | train {tr_acc:7.2%} | val {va_acc:7.2%} | "
              f"{time.time() - t0:5.1f} c{mark}",
              flush=True)
        if bad >= C["patience"]:
            break
    os.replace(model_path(r["tag"]) + ".tmp", model_path(r["tag"]))
    with open(P(f"history_{r['tag']}.json"), "w", encoding="utf-8") as f:
        json.dump(dict(run=r, best_val=best, n_params_M=n_par, history=hist), f, indent=1)
    print(f"  найкраща валідаційна точність {best:.2%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    cm.setup(a.fast)
    todo = [r for r in RUNS if a.only in r["tag"]]
    if a.list:
        for r in todo:
            print(("готово  " if os.path.exists(model_path(r["tag"])) else "        ") + r["tag"])
        print(f"разом {len(todo)}")
        return
    t0 = time.time()
    for i, r in enumerate(todo):
        print(f"\n[{i + 1}/{len(todo)}]", end="")
        train_one(r)
    print(f"\nНавчання завершено за {(time.time() - t0) / 60:.1f} хв")


if __name__ == "__main__":
    main()
