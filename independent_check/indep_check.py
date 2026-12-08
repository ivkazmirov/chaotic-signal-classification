"""Robustness check on an independently generated dataset, written separately from src/.

1) Generate a new dataset (100 classes of the modified Chua system, new initial conditions for every
   signal, k = 0 and 10, white noise) with a different MASTER_SEED.
2) Train GRU and 1D-CNN (three network seeds by default) following the protocol of the article.
3) Evaluate LDA on 117 features and the correlation receiver with u0 references.
4) Compare the networks with the classical methods (exact one-sided McNemar test, Holm correction)
   and print the results next to the values reported in the article.

Usage:  python indep_check.py                  (full run, GPU recommended)
        python indep_check.py --fast           (quick check)
        python indep_check.py --seed 777       (another dataset MASTER_SEED)
        python indep_check.py --stage classic  (data generation, LDA and correlation receiver only)
In Jupyter or Colab, after running this cell: main(['--fast']) or main([]).
Results: indep_results/<seed>/results.json and a table in the console.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.signal import welch
from scipy.stats import binomtest

N_CLASSES = 100
ALPHA_MIN, ALPHA_MAX = 8.5, 11.2
BETA, M0, M1 = 16.0, -1.27, -0.68
U0 = np.array([0.1, 0.2, 0.1, 0.0])
IC_SCALE = 0.1
DT, N_TRANS, N_SIG = 0.01, 2000, 3000
K_LIST = [0, 10]
TRAIN_PER_CLASS = 700
VAL_FRAC = 0.15
SNR_TRAIN = (-10.0, 10.0)
SNR_TEST = [-20, -15, -10, -7, -5, -3, 0, 5, 10]
TEST_PER_SNR = 500
EPOCHS, WARMUP, PATIENCE, BATCH, LR = 60, 5, 8, 128, 1e-3

ARTICLE = {0: {"GRU": "19,4–20,8", "1D-CNN": "6,5–7,0", "LDA": "2,5", "Кор. приймач": "3,9"},
           10: {"GRU": "2,1–3,4", "1D-CNN": "7,3", "LDA": "2,0", "Кор. приймач": "—"}}


def alphas():
    return np.linspace(ALPHA_MIN, ALPHA_MAX, N_CLASSES)


def chua_batch(alpha, ics):
    """RK4 for a batch of initial conditions (n, 4); returns x with shape (n, N_SIG)."""
    alpha = np.broadcast_to(np.asarray(alpha, np.float64), (len(ics),))
    def f(S):
        x, y, z = S[:, 0], S[:, 1], S[:, 2]
        g = M1 * x + 0.5 * (M0 - M1) * (np.abs(x + 1) - np.abs(x - 1))
        return np.stack([alpha * (y - x - g), x - y + z, -BETA * y, -0.05 * z], 1)
    S = ics.astype(np.float64).copy()
    out = np.empty((len(S), N_SIG))
    for n in range(N_TRANS + N_SIG):
        k1 = f(S); k2 = f(S + 0.5 * DT * k1); k3 = f(S + 0.5 * DT * k2); k4 = f(S + DT * k3)
        S = S + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if n >= N_TRANS:
            out[:, n - N_TRANS] = S[:, 0]
    return out


def logistic(x, k):
    lo, hi = x.min(-1, keepdims=True), x.max(-1, keepdims=True)
    h = (x - lo) / (hi - lo + 1e-12)
    for _ in range(k):
        h = 4.0 * h * (1.0 - h)
    return h


def rng_for(seed, *keys):
    return np.random.default_rng(np.random.SeedSequence([seed, *keys]))


def add_noise(H, snr_db, rng):
    p = H.var(-1, keepdims=True)
    sig = np.sqrt(p / 10.0 ** (np.asarray(snr_db).reshape(-1, 1) / 10.0))
    return H + sig * rng.standard_normal(H.shape)


def _gen_train(args):
    seed, cls, n = args
    rng = rng_for(seed, 1, cls)
    base = chua_batch(alphas()[cls], U0 + IC_SCALE * rng.standard_normal((n, 4)))
    snr = rng.uniform(*SNR_TRAIN, n)
    out = {}
    for k in K_LIST:
        nr = rng_for(seed, 2, cls, k)
        out[k] = add_noise(logistic(base, k), snr, nr).astype(np.float32)
    return cls, out, snr


def _gen_test(args):
    seed, si, m = args
    rng = rng_for(seed, 3, si)
    y = rng.integers(0, N_CLASSES, m)
    base = chua_batch(alphas()[y], U0 + IC_SCALE * rng.standard_normal((m, 4)))
    out = {}
    for k in K_LIST:
        nr = rng_for(seed, 4, si, k)
        out[k] = add_noise(logistic(base, k), np.full(m, SNR_TEST[si]), nr).astype(np.float32)
    return si, out, y


def generate(seed, n_tr, m_te, workers, odir):
    path = os.path.join(odir, "data.npz")
    if os.path.exists(path):
        print(f"[gen] {path} вже є — завантажую")
        d = np.load(path)
        return ({k: d[f"Xtr{k}"] for k in K_LIST}, d["ytr"], d["snrtr"],
                {k: d[f"Xte{k}"] for k in K_LIST}, d["yte"], d["snrte"])
    t0 = time.time()
    Xtr = {k: np.empty((N_CLASSES * n_tr, N_SIG), np.float32) for k in K_LIST}
    ytr = np.repeat(np.arange(N_CLASSES), n_tr)
    snrtr = np.empty(N_CLASSES * n_tr, np.float32)
    S = len(SNR_TEST)
    Xte = {k: np.empty((S * m_te, N_SIG), np.float32) for k in K_LIST}
    yte = np.empty(S * m_te, np.int64)
    snrte = np.repeat(np.array(SNR_TEST, np.float32), m_te)
    with Pool(workers) as pool:
        for cls, out, snr in pool.imap_unordered(_gen_train, [(seed, c, n_tr) for c in range(N_CLASSES)]):
            sl = slice(cls * n_tr, (cls + 1) * n_tr)
            for k in K_LIST:
                Xtr[k][sl] = out[k]
            snrtr[sl] = snr
        for si, out, y in pool.imap_unordered(_gen_test, [(seed, i, m_te) for i in range(S)]):
            sl = slice(si * m_te, (si + 1) * m_te)
            for k in K_LIST:
                Xte[k][sl] = out[k]
            yte[sl] = y
    for k in K_LIST:
        assert np.isfinite(Xtr[k]).all() and np.isfinite(Xte[k]).all()
    np.savez(path, ytr=ytr, snrtr=snrtr, yte=yte, snrte=snrte,
             **{f"Xtr{k}": Xtr[k] for k in K_LIST}, **{f"Xte{k}": Xte[k] for k in K_LIST})
    print(f"[gen] готово за {time.time() - t0:.0f} с")
    return Xtr, ytr, snrtr, Xte, yte, snrte


def features(X, chunk=4000):
    if len(X) > chunk:
        return np.vstack([features(X[i:i + chunk], chunk) for i in range(0, len(X), chunk)])
    X = X.astype(np.float64)
    _, p = welch(X, nperseg=64, axis=-1)
    psd = np.log10(p + 1e-12)
    hist = np.empty((len(X), 20))
    for i, x in enumerate(X):
        lo, hi = np.percentile(x, [0.5, 99.5])
        hist[i], _ = np.histogram(x, bins=20, range=(lo, hi + 1e-12), density=True)
    x0 = X - X.mean(1, keepdims=True)
    S = np.fft.rfft(x0, n=2 * X.shape[1], axis=1)
    ac = np.fft.irfft(np.abs(S) ** 2, axis=1)[:, :65]
    acf = ac[:, 1:] / (ac[:, :1] + 1e-12)
    return np.hstack([psd, hist, acf])


def run_lda(Xtr, ytr, Xte):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.preprocessing import StandardScaler
    Ftr, Fte = features(Xtr), features(Xte)
    sc = StandardScaler().fit(Ftr)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(Ftr), ytr)
    return lda.predict(sc.transform(Fte))


def run_corr(Xte, k):
    refs = logistic(chua_batch(alphas(), np.tile(U0, (N_CLASSES, 1))), k)
    half = 0.5 * (refs ** 2).sum(1)
    return np.argmax(Xte.astype(np.float64) @ refs.T - half, axis=1)


def build_nets():
    import torch.nn as nn

    class CNN1D(nn.Module):
        def __init__(self):
            super().__init__()
            ch, layers, cin = [32, 48, 64, 128, 192, 256], [], 1
            for c in ch:
                layers += [nn.Conv1d(cin, c, 5, stride=2, padding=2, bias=False),
                           nn.BatchNorm1d(c), nn.ReLU()]
                cin = c
            self.f = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * cin, N_CLASSES))

        def forward(self, x):
            h = self.f(x.unsqueeze(1))
            return self.head(torch_cat([h.mean(-1), h.amax(-1)]))

    class GRUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(10, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
            self.head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
                                      nn.Linear(128, N_CLASSES))

        def forward(self, x):
            o, _ = self.rnn(x.view(x.size(0), 300, 10))
            return self.head(torch_cat([o[:, -1], o.mean(1)]))

    return {"GRU": GRUNet, "1D-CNN": CNN1D}


def torch_cat(t):
    import torch
    return torch.cat(t, 1)


def znorm(X):
    return ((X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)).astype(np.float32)


def train_net(name, cls, Xtr, ytr, Xte, net_seed, data_seed, epochs, dev):
    import torch
    import torch.nn as nn
    torch.manual_seed(net_seed)
    rng = rng_for(data_seed, 100)
    perm = rng.permutation(len(ytr))
    nv = int(VAL_FRAC * len(ytr))
    va, tr = perm[:nv], perm[nv:]
    Xt = torch.from_numpy(znorm(Xtr)); yt = torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(net_seed)
    ld = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt[tr], yt[tr]),
                                     batch_size=BATCH, shuffle=True, generator=g,
                                     pin_memory=dev.type == "cuda")
    model = cls().to(dev)
    npar = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def predict(X):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                xb = X[i:i + 1024].to(dev)
                with torch.autocast(dev.type, enabled=amp):
                    out.append(model(xb).argmax(1).cpu())
        return torch.cat(out).numpy()

    best, bad, state = -1, 0, None
    for ep in range(epochs):
        lr = LR * (ep + 1) / WARMUP if ep < WARMUP else \
            0.5 * LR * (1 + np.cos(np.pi * (ep - WARMUP) / max(1, epochs - WARMUP)))
        for gr in opt.param_groups:
            gr["lr"] = lr
        model.train(); t0 = time.time()
        for xb, yb in ld:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=amp):
                loss = crit(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        acc = (predict(Xt[va]) == ytr[va]).mean()
        if acc > best:
            best, bad = acc, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"    {name} s{net_seed} ep {ep + 1:2d}  val {acc:6.2%}  lr {lr:.1e}  {time.time() - t0:4.0f} с")
        if bad >= PATIENCE:
            break
    model.load_state_dict(state)
    return predict(torch.from_numpy(znorm(Xte))), npar, float(best)


def wilson(c, n, z=1.96):
    p = c / n; d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return m - h, m + h


def summary(pred, y, snr):
    ok = pred == y
    lo, hi = wilson(ok.sum(), len(ok))
    return dict(acc=float(ok.mean()), ci=[float(lo), float(hi)],
                p_vs_chance=float(binomtest(int(ok.sum()), len(ok), 1 / N_CLASSES, alternative="greater").pvalue),
                per_snr={str(s): float(ok[snr == s].mean()) for s in SNR_TEST})


def mcnemar(pa, pb, y, mask=None):
    a, b = pa == y, pb == y
    if mask is not None:
        a, b = a[mask], b[mask]
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue if n10 + n01 else 1.0
    return dict(n10=n10, n01=n01, p=float(p))


def holm(ps):
    order = np.argsort(ps); m = len(ps); out = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); out[i] = run
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261202, help="MASTER_SEED нового набору даних")
    ap.add_argument("--net-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--stage", choices=["all", "classic"], default="all")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a, _ = ap.parse_known_args(argv)

    n_tr, m_te, epochs = (TRAIN_PER_CLASS, TEST_PER_SNR, EPOCHS) if not a.fast else (30, 40, 2)
    odir = os.path.join("indep_results" + ("_fast" if a.fast else ""), str(a.seed))
    os.makedirs(odir, exist_ok=True)
    print(f"MASTER_SEED = {a.seed}, {n_tr} навч. прикладів на клас, {m_te} тестових на ВСШ")

    Xtr, ytr, snrtr, Xte, yte, snrte = generate(a.seed, n_tr, m_te, a.workers, odir)
    res_path = os.path.join(odir, "results.json")
    res = json.load(open(res_path, encoding="utf-8")) if os.path.exists(res_path) else {}
    hi = snrte >= -10

    dev = None
    if a.stage == "all":
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Пристрій:", dev)
        nets = build_nets()

    for k in K_LIST:
        R = res.setdefault(f"k{k}", {})
        print(f"\n══ k = {k} ══")
        preds = {}
        for m, fn in (("LDA", lambda: run_lda(Xtr[k], ytr, Xte[k])), ("Кор. приймач", lambda: run_corr(Xte[k], k))):
            pfile = os.path.join(odir, f"pred_k{k}_{'LDA' if m == 'LDA' else 'corr'}.npy")
            if not os.path.exists(pfile):
                np.save(pfile, fn())
            preds[m] = np.load(pfile)
            R[m] = summary(preds[m], yte, snrte)
        if dev is not None:
            for name, cls in nets.items():
                for s in a.net_seeds:
                    key = f"{name} s{s}"
                    pfile = os.path.join(odir, f"pred_k{k}_{name}_s{s}.npy")
                    if os.path.exists(pfile):
                        p = np.load(pfile)
                    else:
                        p, npar, bv = train_net(name, cls, Xtr[k], ytr, Xte[k], s, a.seed, epochs, dev)
                        np.save(pfile, p)
                        print(f"  {key}: {npar / 1e6:.2f} млн параметрів, best val {bv:.2%}")
                    R[key] = summary(p, yte, snrte)
                    tests = {m: mcnemar(p, preds[m], yte, hi) for m in ("LDA", "Кор. приймач")}
                    R[key]["mcnemar_from_-10dB"] = tests
        json.dump(res, open(res_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    keys = [(k, n, m) for k in res for n in res[k] if "mcnemar_from_-10dB" in res[k][n]
            for m in res[k][n]["mcnemar_from_-10dB"]]
    if keys:
        ph = holm(np.array([res[k][n]["mcnemar_from_-10dB"][m]["p"] for k, n, m in keys]))
        for (k, n, m), p in zip(keys, ph):
            res[k][n]["mcnemar_from_-10dB"][m]["p_holm"] = float(p)
    json.dump(res, open(res_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    print(f"\nНезалежний набір (MASTER_SEED = {a.seed}), білий шум, усі ВСШ, %")
    print(f"{'k':>3} {'метод':<16}{'новий набір':>12}{'95 % ДІ':>16}{'стаття':>12}{'−10 дБ':>8}{'0 дБ':>7}{'+10 дБ':>8}   Мак-Немар (Холм) vs LDA / кор.")
    for k in K_LIST:
        for n, r in res[f"k{k}"].items():
            base = n.split(" s")[0]
            mc = r.get("mcnemar_from_-10dB")
            mcs = "" if not mc else "   " + " / ".join(f"p={v.get('p_holm', v['p']):.1e}" for v in mc.values())
            print(f"{k:>3} {n:<16}{100 * r['acc']:>11.1f} {100 * r['ci'][0]:>7.1f}–{100 * r['ci'][1]:<6.1f}"
                  f"{ARTICLE[k].get(base, ''):>12}{100 * r['per_snr']['-10']:>8.1f}{100 * r['per_snr']['0']:>7.1f}"
                  f"{100 * r['per_snr']['10']:>8.1f}{mcs}")
    print(f"\nЗбережено: {res_path}")


def _in_notebook():
    try:
        get_ipython  # noqa: F821
        return True
    except NameError:
        return False


if __name__ == "__main__":
    if _in_notebook():
        print("Код завантажено. Запуск у Colab: main(['--fast']) або main([])")
    else:
        main()