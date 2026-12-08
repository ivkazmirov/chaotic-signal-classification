"""Evaluate all methods and compute every result of the article; results go to res_*.json,
summary tables to the console.

Parts (--parts, all by default):
  nets       accuracy of all trained networks (networks trained on one realization also on new ones)
  classical  LDA (with and without excision) and the correlation receiver on the same test signals
  extra      SNR-specific LDA (k = 0); classical features on 1000 noise-free realizations (k = 10, 15, 20);
             correlation receiver with exact references and bound (8); sensitivity to initial conditions
  lyap       largest Lyapunov exponent for every alpha (confirms the chaotic regime)
  ldak       SNR-specific LDA at k = 5 and 10
  stats      Holm correction of all p-values; network-versus-classical comparisons (exact McNemar test on
             the same signals, z-test for the SNR-specific LDA)
  shuffle    control experiment: permutation of sample blocks and of samples within blocks (L = 50, 150, 500)
  spread     class overlap: 10 adjacent versus 10 spread alpha values, k = 0 (1D-CNN and LDA)
  robust     robustness checks: accuracy within the training SNR range, |delta theta|, k* rule on decimated
             signals, excision thresholds, gradient boosting on the same features
  report     summary tables

Usage:  python evaluate.py --workers 2
        python evaluate.py --fast
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

import common as cm
from common import C, D, P
import datasets as ds
import train as tr


def part_nets():
    if cm.torch is None:
        print("  PyTorch не встановлено — тест мереж пропущено")
        return
    torch = cm.torch
    dev = cm.device()
    res = cm.load_json("res_nets.json")
    for r in tr.RUNS:
        mp = tr.model_path(r["tag"])
        pname = f"pred_{r['tag']}.npz"
        if not os.path.exists(mp) or (r["tag"] in res and os.path.exists(P(pname))):
            continue
        m = cm.ARCHS[r["arch"]](C["n_classes"]).to(dev)
        m.load_state_dict(torch.load(mp, map_location=dev))
        out, preds = dict(run=r), {}
        tests = [("own", r["new_ic"])] + ([("new", True)] if not r["new_ic"] else [])
        for key, new_ic in tests:
            R, y, snr = ds.load_test(new_ic, r["k"], r["noise"])
            preds[key] = cm.predict(m, cm.net_input(r["arch"], R), dev)
            out[key] = cm.per_snr(preds[key], y, snr)
        cm.save_preds(pname, preds)
        if r["tag"] in res:
            old, new = res[r["tag"]]["own"]["all"]["acc"], out["own"]["all"]["acc"]
            print(f"  {r['tag']:<44} передбачення збережено ({new:.2%}; у res_nets.json {old:.2%})"
                  + ("" if abs(new - old) < 0.002 else "   УВАГА: розбіжність"), flush=True)
            continue
        res[r["tag"]] = out
        print(f"  {r['tag']:<44} {out['own']['all']['acc']:7.2%}"
              + (f"   на нових: {out['new']['all']['acc']:6.2%}" if "new" in out else ""), flush=True)
        cm.save_json("res_nets.json", res)


def _feats(new_ic, k, noise, pre, name):
    cache = D(f"feats_{name}_{ds.ic_name(new_ic)}_k{k}_{noise}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["Ftr"], d["ytr"], d["Fte"]
    Rtr, ytr, _ = ds.load_train(new_ic, k, noise, ds.N_MAIN)
    Rte, _, _ = ds.load_test(new_ic, k, noise)
    Ftr = cm.features_chunked(Rtr, pre, desc=f"ознаки {name} k={k} {noise} (навч.)")
    Fte = cm.features_chunked(Rte, pre, desc=f"ознаки {name} k={k} {noise} (тест)")
    cm.save_npz_atomic(cache, Ftr=Ftr, ytr=ytr, Fte=Fte)
    return Ftr, ytr, Fte


def part_classical():
    res = cm.load_json("res_classical.json")
    for noise in ("awgn", "complex"):
        for k in ds.K_ALL:
            key = f"new_k{k}_{noise}"
            pname = f"pred_cls_{key}.npz"
            if key in res and (k not in PAIRED_K or os.path.exists(P(pname))):
                continue
            R, y, snr = ds.load_test(True, k, noise)
            corr = cm.Correlator(cm.fixed_refs(k))
            preds = {"LDA": cm.lda_fit_predict(*_feats(True, k, noise, None, "plain")),
                     "Кор. приймач (u0)": corr.coherent(R)}
            if noise == "complex":
                preds["LDA + вирізання"] = cm.lda_fit_predict(*_feats(True, k, noise, cm.excise, "excise"))
                preds["Кор. приймач (u0) + вирізання"] = corr.coherent_excised(R)
            cm.save_preds(pname, preds)
            out = {m_: cm.per_snr(p_, y, snr) for m_, p_ in preds.items()}
            if key in res:
                print(f"  {key:<20} передбачення збережено" + "".join(
                    f"  {m}: {e['all']['acc']:.2%} (було {res[key][m]['all']['acc']:.2%})" for m, e in out.items()), flush=True)
                continue
            res[key] = out
            print(f"  {key:<20}" + "".join(f"  {m}: {e['all']['acc']:.2%}" for m, e in out.items()), flush=True)
            cm.save_json("res_classical.json", res)
    if "fixed_k20_complex" not in res:
        R, y, snr = ds.load_test(False, 20, "complex")
        corr = cm.Correlator(cm.fixed_refs(20))
        res["fixed_k20_complex"] = {"Кор. приймач": cm.per_snr(corr.coherent(R), y, snr),
                                    "Кор. приймач + вирізання": cm.per_snr(corr.coherent_excised(R), y, snr)}
        cm.save_json("res_classical.json", res)


N_EXTRA = 1000
PAIRED_K = (0, 5, 10)
SNR_LDA = [-10, 0, 10]


def _extra_worker(cls):
    n = N_EXTRA if not cm.IS_FAST else 40
    rng = cm.rng_for("extra", cls)
    base = cm.chua(cm.alphas()[cls], cm.IC0 + cm.IC_SCALE * rng.standard_normal((n, 4)))
    out = {f"k0_{s}": cm.features(cm.zscore(cm.awgn(base, s, rng)))[0] for s in SNR_LDA}
    for k in (10, 15, 20):
        out[f"k{k}_clean"] = cm.features(cm.zscore(cm.logistic(base, k)))[0]
    out["white"] = cm.features(cm.zscore(rng.random(base.shape)))[0]
    return cls, out


def part_extra(workers):
    res = cm.load_json("res_extra.json")
    Nc = C["n_classes"]
    if "lda_per_snr_k0" not in res:
        F = {}
        with Pool(workers, initializer=cm.init_worker, initargs=(cm.IS_FAST,)) as pool:
            for cls, out in cm.tqdm(pool.imap_unordered(_extra_worker, range(Nc)), total=Nc, desc="extra"):
                for key, f in out.items():
                    F.setdefault(key, {})[cls] = f
        n = len(next(iter(F["white"].values())))
        y = np.repeat(np.arange(Nc), n)
        trm = np.tile(np.arange(n), Nc) < int(0.7 * n)
        stack = {key: np.concatenate([d[c] for c in range(Nc)]) for key, d in F.items()}
        npsd = 33
        res["lda_per_snr_k0"] = {f"{s}": cm.acc(cm.lda_fit_predict(stack[f"k0_{s}"][trm], y[trm],
                                                                   stack[f"k0_{s}"][~trm]) == y[~trm]) for s in SNR_LDA}
        res["clean_1000"] = {}
        for key in ("k10_clean", "k15_clean", "k20_clean", "white"):
            Fm = stack[key]
            res["clean_1000"][key] = dict(
                lda=cm.acc(cm.lda_fit_predict(Fm[trm], y[trm], Fm[~trm]) == y[~trm]),
                fisher_psd=cm.fisher(Fm[:, :npsd], y), null=1.0 / n)
        cm.save_json("res_extra.json", res)

    if "newreal" not in res:
        snr = np.arange(-30, -9, 1.0)
        T = 30 if not cm.IS_FAST else 3
        rng = cm.rng_for("newreal")
        hits = np.zeros(len(snr), int)
        for _ in cm.tqdm(range(T), desc="нові еталони"):
            refs = cm.logistic(cm.chua(cm.alphas(), cm.IC0 + cm.IC_SCALE * rng.standard_normal((Nc, 4))), 20)
            corr = cm.Correlator(refs)
            for i, s in enumerate(snr):
                hits[i] += int(np.sum(corr.coherent(cm.awgn(refs, s, rng)) == np.arange(Nc)))
        n = T * Nc
        res["newreal"] = dict(snr=snr.tolist(),
                              acc=[cm.acc(np.r_[np.ones(h, bool), np.zeros(n - h, bool)]) for h in hits],
                              bound=cm.union_bound_acc(cm.fixed_refs(20), snr))
        cm.save_json("res_extra.json", res)

    if "sensitivity" not in res:
        rng = cm.rng_for("sens")
        deltas = [1e-10, 1e-8, 1e-6]
        idx = np.linspace(0, Nc - 1, min(10, Nc)).astype(int)
        acc_c = {k: np.zeros(len(deltas)) for k in (0, 20)}
        for c in idx:
            b0 = cm.chua(cm.alphas()[c], cm.IC0[None])[0]
            for _ in range(5):
                u = rng.standard_normal(4)
                u /= np.linalg.norm(u)
                B = cm.chua(cm.alphas()[c], cm.IC0[None] + np.array(deltas)[:, None] * u[None])
                for k in (0, 20):
                    r0 = cm.logistic(b0, k)
                    acc_c[k] += np.abs([np.corrcoef(r0, r)[0, 1] for r in cm.logistic(B, k)])
        res["sensitivity"] = dict(deltas=deltas, **{f"k{k}": (v / (len(idx) * 5)).tolist() for k, v in acc_c.items()})
        cm.save_json("res_extra.json", res)


def part_lyap():
    res = cm.load_json("res_extra.json")
    if "lyapunov" in res:
        return
    A = cm.alphas()
    T, skip, d0 = (60000, 5000, 1e-8) if not cm.IS_FAST else (3000, 500, 1e-8)
    lam = {}
    for name, ic in (("u0", cm.IC0), ("u1", [0.15, 0.05, 0.0, 0.2])):
        S = np.tile(np.asarray(ic, float)[:, None], (1, len(A)))
        for _ in range(skip):
            S = cm.rk4_step(S, A)
        Pp = S.copy()
        Pp[0] += d0
        L = np.zeros(len(A))
        for i in cm.tqdm(range(T), desc=f"Ляпунов ({name})"):
            S, Pp = cm.rk4_step(S, A), cm.rk4_step(Pp, A)
            if i % 10 == 9:
                d = np.sqrt(((Pp - S)[:3] ** 2).sum(0))
                L += np.log(d / d0)
                Pp = S + (Pp - S) * d0 / d
        lam[name] = (L / (T * cm.DT)).tolist()
    lmin = np.minimum(lam["u0"], lam["u1"])
    res["lyapunov"] = dict(min=float(lmin.min()), mean=float(lmin.mean()), per_alpha=lmin.tolist())
    cm.save_json("res_extra.json", res)


K_LDA = [5, 10]


def _ldak_worker(cls):
    n = N_EXTRA if not cm.IS_FAST else 40
    rng = cm.rng_for("extra_k510", cls)
    base = cm.chua(cm.alphas()[cls], cm.IC0 + cm.IC_SCALE * rng.standard_normal((n, 4)))
    out = {}
    for k in K_LDA:
        H = cm.logistic(base, k)
        for s in SNR_LDA:
            out[f"k{k}_{s}"] = cm.features(cm.zscore(cm.awgn(H, s, rng)))[0]
    return cls, out


def part_ldak(workers):
    res = cm.load_json("res_extra.json")
    if "lda_per_snr_k5_k10" in res:
        return
    Nc = C["n_classes"]
    F = {}
    with Pool(workers, initializer=cm.init_worker, initargs=(cm.IS_FAST,)) as pool:
        for cls, out in cm.tqdm(pool.imap_unordered(_ldak_worker, range(Nc)), total=Nc, desc="LDA k=5,10"):
            for key, f in out.items():
                F.setdefault(key, {})[cls] = f
    n = len(next(iter(F.values()))[0])
    y = np.repeat(np.arange(Nc), n)
    trm = np.tile(np.arange(n), Nc) < int(0.7 * n)
    out = {}
    for key, d in F.items():
        X = np.concatenate([d[c] for c in range(Nc)])
        out[key] = cm.acc(cm.lda_fit_predict(X[trm], y[trm], X[~trm]) == y[~trm])
    res["lda_per_snr_k5_k10"] = out
    cm.save_json("res_extra.json", res)


SPREAD_SETS = {"adjacent": list(range(45, 55)), "spread": list(range(0, 100, 11))[:10]}


def _spread_data(classes, tag):
    n_tr = 700 if not cm.IS_FAST else 40
    n_snr = 30 if not cm.IS_FAST else 4
    Rtr, ytr, Rte, yte, ste = [], [], [], [], []
    for j, c in enumerate(classes):
        rng = cm.rng_for("spread", tag, c)
        a = np.full(n_tr, cm.ALPHAS[c])
        n_low = int(0.6 * n_tr)
        snr = np.concatenate([rng.uniform(-10, -3, n_low), rng.uniform(-3, 10, n_tr - n_low)])
        H = cm.logistic(cm.chua(a, cm.IC0 + cm.IC_SCALE * rng.standard_normal((n_tr, 4))), 0)
        Rtr.append(cm.zscore(cm.awgn(H, snr, rng)))
        ytr += [j] * n_tr
        for s in cm.SNR_TEST:
            a = np.full(n_snr, cm.ALPHAS[c])
            H = cm.logistic(cm.chua(a, cm.IC0 + cm.IC_SCALE * rng.standard_normal((n_snr, 4))), 0)
            Rte.append(cm.awgn(H, s, rng))
            yte += [j] * n_snr
            ste += [s] * n_snr
    return np.concatenate(Rtr), np.array(ytr), np.concatenate(Rte), np.array(yte), np.array(ste, float)


def _spread_cnn(R, y, n_cls):
    """Train and test a 1D-CNN with the main training settings (one seed)."""
    import torch
    import torch.nn as nn
    dev = cm.device()
    X, Y = torch.from_numpy(R.astype(np.float32)).unsqueeze(1), torch.from_numpy(y.astype(np.int64))
    perm = np.random.default_rng(0).permutation(len(Y))
    cut = int(0.85 * len(Y))
    tri, vai = torch.from_numpy(perm[:cut]), torch.from_numpy(perm[cut:])
    torch.manual_seed(cm.MASTER_SEED)
    ld = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X[tri], Y[tri]),
                                     batch_size=128, shuffle=True, drop_last=True)
    model = cm.ARCHS["cnn1d"](n_cls).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tr.LR["cnn1d"], weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    E = C["epochs"]
    best, bad, state = -1.0, 0, None
    for ep in range(E):
        lr_max = tr.LR["cnn1d"]
        lr = (lr_max * (ep + 1) / tr.WARMUP if ep < tr.WARMUP else
              tr.LR_MIN + 0.5 * (lr_max - tr.LR_MIN) * (1 + np.cos(np.pi * (ep - tr.WARMUP) / max(1, E - tr.WARMUP))))
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        for xb, yb in ld:
            xb, yb = xb.to(dev), yb.to(dev)
            loss = crit(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            va = (model(X[vai].to(dev)).argmax(1).cpu() == Y[vai]).float().mean().item()
        if va > best:
            best, bad, state = va, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= C["patience"]:
                break
    model.load_state_dict(state)
    return model, dev


def part_spread():
    if cm.torch is None:
        print("  spread: немає PyTorch — пропущено")
        return
    import torch
    res = cm.load_json("res_extra.json")
    out = res.get("spread", {})
    for name, classes in SPREAD_SETS.items():
        if name in out:
            continue
        Rtr, ytr, Rte, yte, ste = _spread_data(classes, name)
        r = {"alphas": [float(cm.ALPHAS[c]) for c in classes]}
        r["LDA"] = cm.per_snr(cm.lda_fit_predict(cm.features_chunked(Rtr), ytr, cm.features_chunked(Rte)), yte, ste,
                              chance=1 / len(classes))
        model, dev = _spread_cnn(Rtr, ytr, len(classes))
        with torch.no_grad():
            p = np.concatenate([model(torch.from_numpy(cm.zscore(Rte[i:i + 512]).astype(np.float32))
                                      .unsqueeze(1).to(dev)).argmax(1).cpu().numpy() for i in range(0, len(Rte), 512)])
        r["cnn1d"] = cm.per_snr(p, yte, ste, chance=1 / len(classes))
        out[name] = r
        res["spread"] = out
        cm.save_json("res_extra.json", res)
        print(f"  spread {name}: LDA {r['LDA']['all']['acc']:.2%}, 1D-CNN {r['cnn1d']['all']['acc']:.2%}", flush=True)


def part_stats():
    """Holm correction and network-versus-classical comparisons; adds p_holm and comparisons to res_*.json."""
    nets, cls, ex = cm.load_json("res_nets.json"), cm.load_json("res_classical.json"), cm.load_json("res_extra.json")
    entries = []
    for t, r in nets.items():
        for part in ("own", "new"):
            entries += [e for e in r.get(part, {}).values()]
    for key, meths in cls.items():
        for m, d in meths.items():
            entries += list(d.values())
    if entries:
        for e, ph in zip(entries, cm.holm([e["p"] for e in entries])):
            e["p_holm"] = float(ph)
        cm.save_json("res_nets.json", nets)
        cm.save_json("res_classical.json", cls)

    comp = []
    tests = {}

    def truth(k, noise):
        if (k, noise) not in tests:
            _, y, snr = ds.load_test(True, k, noise)
            tests[(k, noise)] = (y, snr)
        return tests[(k, noise)]

    def add_paired(name, tag, noise, meth, s, ne, ce, k=0):
        pn, pc = cm.load_preds(f"pred_{tag}.npz"), cm.load_preds(f"pred_cls_new_k{k}_{noise}.npz")
        if pn is None or pc is None or meth not in pc:
            print(f"  {name}: немає збережених передбачень — запустіть --parts nets classical")
            return
        y, snr = truth(k, noise)
        sel = np.ones(len(y), bool) if s == "all" else snr == float(s)
        p, b_, c_ = cm.mcnemar_p((pn["own"] == y)[sel], (pc[meth] == y)[sel])
        comp.append(dict(name=name, test="McNemar", net=ne["acc"], cls=ce["acc"], b=b_, c=c_, p=p))

    def add_indep(name, ne, ce):
        comp.append(dict(name=name, test="z", net=ne["acc"], cls=ce["acc"],
                         p=cm.two_prop_p(ne["k"], ne["n"], ce["k"], ce["n"])))

    t0 = "gru_new_k0_awgn_n700_s0"
    g0, c0 = nets.get(t0, {}).get("own", {}), cls.get("new_k0_awgn", {})
    for s in ("-10", "-7", "-5", "-3", "0", "5", "10", "all"):
        if s in g0:
            for m in ("LDA", "Кор. приймач (u0)"):
                if m in c0:
                    add_paired(f"k=0, білий шум, {s} дБ: GRU проти {m}", t0, "awgn", m, s, g0[s], c0[m][s])
    for s_ in ("-10", "0", "10"):
        lp = ex.get("lda_per_snr_k0", {}).get(s_)
        if lp and s_ in g0:
            add_indep(f"k=0, білий шум, {s_} дБ: GRU проти LDA окремо під ВСШ", g0[s_], lp)
    cc = cls.get("new_k0_complex", {})
    for arch, nm in (("gru", "GRU"), ("cnn1d", "1D-CNN")):
        t = f"{arch}_new_k0_complex_n700_s0"
        gc = nets.get(t, {}).get("own", {})
        if "all" in gc:
            for m, d in cc.items():
                add_paired(f"k=0, завади, усі ВСШ: {nm} проти {m}", t, "complex", m, "all", gc["all"], d["all"])
    for k, noise in ((5, "awgn"), (10, "awgn"), (5, "complex")):
        ck = cls.get(f"new_k{k}_{noise}", {})
        for arch, nm in (("gru", "GRU"), ("cnn1d", "1D-CNN")):
            t = f"{arch}_new_k{k}_{noise}_n700_s0"
            gk = nets.get(t, {}).get("own", {})
            if "all" in gk:
                for m, d in ck.items():
                    add_paired(f"k={k}, {'білий шум' if noise == 'awgn' else 'завади'}, усі ВСШ: {nm} проти {m}",
                               t, noise, m, "all", gk["all"], d["all"], k=k)
    if comp:
        for c, ph in zip(comp, cm.holm([c["p"] for c in comp])):
            c["p_holm"] = float(ph)
        ex["comparisons"] = comp
        cm.save_json("res_extra.json", ex)


TRAIN_SNR = ["-10", "-7", "-5", "-3", "0", "5", "10"]
K_STAR = list(range(4, 19))
DECIM = (1, 2, 4)


def _pooled(d):
    k = sum(d[s]["k"] for s in TRAIN_SNR)
    n = sum(d[s]["n"] for s in TRAIN_SNR)
    return cm.acc(np.r_[np.ones(k, bool), np.zeros(n - k, bool)])


def _kstar_worker(args):
    """Noise-free signals integrated dec times longer and decimated by dec (delta theta grows dec times)."""
    dec, cls, n = args
    rng = cm.rng_for("review_kstar", dec, cls)
    S = (cm.IC0 + cm.IC_SCALE * rng.standard_normal((n, 4))).T.copy()
    out = np.empty((cm.N_SIG, n))
    a = cm.alphas()[cls]
    for i in range(cm.WARMUP + cm.N_SIG * dec):
        S = cm.rk4_step(S, a)
        j = i - cm.WARMUP
        if j >= 0 and j % dec == 0:
            out[j // dec] = S[0]
    x = out.T
    h0 = (x - x.min(1, keepdims=True)) / (x.max(1, keepdims=True) - x.min(1, keepdims=True) + 1e-12)
    dth = float(np.median(np.abs(np.diff(np.arcsin(np.sqrt(np.clip(h0, 0, 1))), axis=1))))
    return dec, cls, {k: cm.features(cm.zscore(cm.logistic(h0, k)))[0] for k in K_STAR}, dth


def part_robust(workers):
    ex = cm.load_json("res_extra.json")
    nets, cls = cm.load_json("res_nets.json"), cm.load_json("res_classical.json")
    Nc = C["n_classes"]

    tr_ = {t: {key: _pooled(v[key]) for key in ("own", "new") if key in v} for t, v in nets.items()}
    for key, v in cls.items():
        for m, d in v.items():
            if all(s in d for s in TRAIN_SNR):
                tr_[f"{key}|{m}"] = _pooled(d)
    ex["trainrange"] = tr_
    cm.save_json("res_extra.json", ex)

    if "dtheta" not in ex:
        rng = cm.rng_for("review_dtheta")
        c = np.repeat(np.arange(Nc), 20)
        h0 = cm.signals(0, c, len(c), rng, True)
        d = np.abs(np.diff(np.arcsin(np.sqrt(np.clip(h0, 0, 1))), axis=1))
        ex["dtheta"] = dict(mean=float(d.mean()), median=float(np.median(d)), n_signals=len(c))
        cm.save_json("res_extra.json", ex)

    if "kstar" not in ex:
        n = 300 if not cm.IS_FAST else 20
        F, DT = {}, {}
        jobs = [(d, c, n) for d in DECIM for c in range(Nc)]
        with Pool(workers, initializer=cm.init_worker, initargs=(cm.IS_FAST,)) as pool:
            for d, c, f, dth in cm.tqdm(pool.imap_unordered(_kstar_worker, jobs), total=len(jobs), desc="k*"):
                F[(d, c)] = f
                DT.setdefault(d, []).append(dth)
        y = np.repeat(np.arange(Nc), n)
        trm = np.tile(np.arange(n), Nc) < int(0.7 * n)
        out = {}
        for d in DECIM:
            r = out[str(d)] = dict(dtheta_median=float(np.median(DT[d])), k=K_STAR, lda=[], fisher=[])
            for k in K_STAR:
                Fm = np.concatenate([F[(d, c)][k] for c in range(Nc)])
                r["lda"].append(cm.acc(cm.lda_fit_predict(Fm[trm], y[trm], Fm[~trm]) == y[~trm]))
                r["fisher"].append(cm.fisher(Fm[:, :33], y))
        ex["kstar"] = dict(n_per_class=n, by_dec=out)
        cm.save_json("res_extra.json", ex)

    if "excise_thr" not in ex:
        R, y, snr = ds.load_test(True, 0, "complex")
        corr = cm.Correlator(cm.fixed_refs(0))
        Z = corr.c / np.sqrt(corr.cn)[:, None]
        out = {}
        for thr in (3.0, 10.0, 20.0):
            pre = lambda x, t=thr: cm.excise(x, t)
            out[f"{thr:g}"] = {"LDA": cm.per_snr(cm.lda_fit_predict(*_feats(True, 0, "complex", pre, f"excise{thr:g}")), y, snr),
                               "corr": cm.per_snr(np.argmax(pre(R) @ Z.T, 1), y, snr)}
        ex["excise_thr"] = out
        cm.save_json("res_extra.json", ex)

    out = ex.get("boost", {})
    for k in (0, 5, 10):
        key = f"new_k{k}_awgn"
        if key in out:
            continue
        from sklearn.ensemble import HistGradientBoostingClassifier
        Ftr, ytr, Fte = _feats(True, k, "awgn", None, "plain")
        _, yte, ste = ds.load_test(True, k, "awgn")
        gb = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_leaf_nodes=31, early_stopping=False,
                                            random_state=cm.skey("review_boost") % (2 ** 31)).fit(Ftr, ytr)
        out[key] = {"boost": cm.per_snr(gb.predict(Fte), yte, ste), "iters": int(gb.n_iter_)}
        print(f"  бустинг {key}: {out[key]['boost']['all']['acc']:.2%}", flush=True)
        ex["boost"] = out
        cm.save_json("res_extra.json", ex)


SHUF_L = (50, 150, 500)
SHUF_TAGS = [f"{a}_new_k{k}_awgn_n700_s0" for k in (0, 10) for a in ("gru", "cnn1d")] + ["resnet_new_k0_awgn_n700_s0"]


def shuffle_signals(R, L, mode, rng):
    """Permute blocks of L samples (mode='blocks') or samples within each block (mode='inner')."""
    n = R.shape[1] // L * L
    X = R[:, :n].reshape(len(R), -1, L)
    if mode == "blocks":
        idx = np.argsort(rng.random(X.shape[:2]), 1)
        X = np.take_along_axis(X, idx[:, :, None], 1)
    else:
        idx = np.argsort(rng.random(X.shape), 2)
        X = np.take_along_axis(X, idx, 2)
    out = R.copy()
    out[:, :n] = X.reshape(len(R), n)
    return out


def part_shuffle():
    if cm.torch is None:
        print("  shuffle: немає PyTorch — пропущено")
        return
    torch = cm.torch
    dev = cm.device()
    ex = cm.load_json("res_extra.json")
    out = ex.get("shuffle", {})
    for t in SHUF_TAGS:
        r = next((x for x in tr.RUNS if x["tag"] == t), None)
        if r is None or t in out or not os.path.exists(tr.model_path(t)):
            continue
        m = cm.ARCHS[r["arch"]](C["n_classes"]).to(dev)
        m.load_state_dict(torch.load(tr.model_path(t), map_location=dev))
        R, y, snr = ds.load_test(True, r["k"], r["noise"])
        res = {"orig": cm.per_snr(cm.predict(m, cm.net_input(r["arch"], R), dev), y, snr)}
        for L in SHUF_L:
            for mode in ("blocks", "inner"):
                Rs = shuffle_signals(R, L, mode, cm.rng_for("shuffle", t, mode, L))
                res[f"{mode}{L}"] = cm.per_snr(cm.predict(m, cm.net_input(r["arch"], Rs), dev), y, snr)
        out[t] = res
        ex["shuffle"] = out
        cm.save_json("res_extra.json", ex)
        print(f"  shuffle {t}: без змін {res['orig']['all']['acc']:.2%}" + "".join(
            f", L={L}: {res[f'blocks{L}']['all']['acc']:.2%} / {res[f'inner{L}']['all']['acc']:.2%}" for L in SHUF_L),
              flush=True)


def part_report():
    nets = cm.load_json("res_nets.json")
    cls = cm.load_json("res_classical.json")
    ex = cm.load_json("res_extra.json")

    def a(e):
        return f"{e['acc']:6.2%}"

    def mean_rng(tags, key="all", part="own"):
        v = [nets[t][part][key]["acc"] for t in tags if t in nets]
        return (np.mean(v), min(v), max(v), len(v)) if v else None

    print("\n══ Залежність від k (усі ВСШ; у дужках +10 дБ) ══")
    for noise in ("awgn", "complex"):
        print(f"  [{noise}]")
        for k in ds.K_ALL:
            line = f"   k={k:<3}"
            for arch in ("gru", "cnn1d"):
                tags = [r["tag"] for r in tr.RUNS if r["arch"] == arch and r["new_ic"] and r["k"] == k
                        and r["noise"] == noise and r["n"] == ds.N_MAIN]
                m = mean_rng(tags)
                m10 = mean_rng(tags, "10")
                if m:
                    line += f"  {arch}: {m[0]:6.2%} [{m[1]:.2%}–{m[2]:.2%}, {m[3]} seed] ({m10[0]:.1%})"
            for meth, e in cls.get(f"new_k{k}_{noise}", {}).items():
                line += f"  {meth}: {a(e['all'])} ({e['10']['acc']:.1%})"
            print(line)

    print("\n══ k = 0, білий шум, ВСШ −10 / 0 / +10 дБ ══")
    for r in tr.RUNS:
        if r["new_ic"] and r["k"] == 0 and r["noise"] == "awgn" and r["tag"] in nets:
            e = nets[r["tag"]]["own"]
            print(f"   {r['tag']:<40} " + " / ".join(f"{e[s]['acc']:.1%}" for s in ("-10", "0", "10"))
                  + f"   усі {a(e['all'])}")
    if "lda_per_snr_k0" in ex:
        print("   LDA окремо для ВСШ                       " + " / ".join(
            f"{ex['lda_per_snr_k0'][str(s)]['acc']:.1%}" for s in SNR_LDA))

    print("\n══ k = 20, нові реалізації, білий шум (верхня 95 % межа) ══")
    for r in tr.RUNS:
        if r["new_ic"] and r["k"] == 20 and r["noise"] == "awgn" and r["n"] == ds.N_MAIN and r["tag"] in nets:
            e = nets[r["tag"]]["own"]["all"]
            print(f"   {r['tag']:<40} {a(e)}  p={e['p']:.2g}  межа {e['upper95']:.2%}")
    if "new_k20_awgn" in cls:
        e = cls["new_k20_awgn"]["Кор. приймач (u0)"]["all"]
        print(f"   {'Кор. приймач (u0)':<40} {a(e)}  p={e['p']:.2g}  межа {e['upper95']:.2%}")

    print("\n══ Повторювана реалізація: тест на тій самій / на нових реалізаціях (усі ВСШ) ══")
    for noise in ("awgn", "complex"):
        print(f"  [{noise}]")
        for k in ds.K_ALL:
            line = f"   k={k:<3}"
            for arch in ("gru", "cnn1d", "resnet"):
                t = f"{arch}_fixed_k{k}_{noise}_n{ds.N_MAIN}_s0"
                if t in nets:
                    line += f"  {arch}: {a(nets[t]['own']['all'])} / {a(nets[t]['new']['all'])}"
            tn = f"gru_new_k{k}_{noise}_n{ds.N_MAIN}_s0"
            if tn in nets:
                line += f"   (GRU, навчена на нових: {a(nets[tn]['own']['all'])})"
            print(line)

    print("\n══ Відомий сигнал у складній завадовій обстановці (k = 20) ══")
    for r in tr.RUNS:
        if not r["new_ic"] and r["noise"] == "complex" and r["k"] == 20 and r["tag"] in nets:
            print(f"   {r['tag']:<40} {a(nets[r['tag']]['own']['all'])}")
    for meth, e in cls.get("fixed_k20_complex", {}).items():
        print(f"   {meth:<40} {a(e['all'])}")

    if "shuffle" in ex:
        print("\n══ Перемішування в тестових сигналах, білий шум (усі ВСШ): блоків між собою / відліків усередині блоків ══")
        for t, r in ex["shuffle"].items():
            print(f"   {t:<30} без змін {a(r['orig']['all'])}" + "".join(
                f"  L={L}: {a(r[f'blocks{L}']['all'])} / {a(r[f'inner{L}']['all'])}" for L in SHUF_L))
    if "clean_1000" in ex:
        print("\n══ Класика без шуму, 1000 реалізацій на клас ══")
        for key, e in ex["clean_1000"].items():
            print(f"   {key:<10} LDA {a(e['lda'])}  Фішер {e['fisher_psd']:.5f} (нуль ≈ {e['null']:.4f})")
    if "lda_per_snr_k5_k10" in ex:
        print("\n══ LDA окремо для кожного ВСШ (1000 реалізацій на клас), k = 5 і 10: −10 / 0 / +10 дБ ══")
        for k in K_LDA:
            print(f"   k={k}: " + " / ".join(a(ex["lda_per_snr_k5_k10"][f"k{k}_{s}"]) for s in SNR_LDA))
    if "spread" in ex:
        print("\n══ Перекриття класів, 10 класів, k = 0 (випадковий вибір 10 %): усі ВСШ (+10 дБ) ══")
        for name, r in ex["spread"].items():
            print(f"   {name:<9} α {r['alphas'][0]:.2f}…{r['alphas'][-1]:.2f}:  " + "  ".join(
                f"{m} {a(r[m]['all'])} ({a(r[m]['10'])})" for m in ("cnn1d", "LDA")))
    print("\n══ Контроль навчання: точність на навчальних даних і на валідації (найкраща епоха) ══")
    for r in tr.RUNS:
        hp = P(f"history_{r['tag']}.json")
        if r["new_ic"] and r["k"] in (10, 15, 20) and os.path.exists(hp):
            h = cm.load_json(os.path.basename(hp)).get("history", [])
            if h and "train_acc" in h[0]:
                b = max(h, key=lambda e: e["val_acc"])
                print(f"   {r['tag']:<40} епох {len(h):2d}  train {b['train_acc']:6.2%}  val {b['val_acc']:6.2%}"
                      f"  (макс. train {max(e['train_acc'] for e in h):6.2%})")
    if "comparisons" in ex:
        print("\n══ Мережа точніша за класику? Однобічні тести (Мак-Немара на тих самих сигналах; z — незалежні"
              " вибірки), p з поправкою Холма ══")
        for c in ex["comparisons"]:
            bc = f"  b/c = {c['b']}/{c['c']}" if "b" in c else ""
            print(f"   {c['name']:<60} {c['net']:6.2%} проти {c['cls']:6.2%}   {c.get('test', 'z'):<7}"
                  f" p_Holm = {c['p_holm']:.1e}{bc}")
    below = [(t, v["own"]["all"]) for t, v in nets.items() if v["own"]["all"]["acc"] < 1.0 / C["n_classes"]]
    if below:
        from scipy.stats import binomtest
        print("\n══ Точність нижче випадкового вибору: двобічний біноміальний тест (до поправки Холма) ══")
        for t, e in below:
            p2 = binomtest(e["k"], e["n"], 1.0 / C["n_classes"]).pvalue
            print(f"   {t:<40} {a(e)}   p = {p2:.3f}")
    if "trainrange" in ex:
        t = ex["trainrange"]
        print("\n══ Лише навчальний діапазон ВСШ −10…+10 дБ (k = 0) ══")
        for name in [x for x in t if "_k0_" in x and "|" not in x and "fixed" not in x] + \
                    [x for x in t if x.startswith("new_k0_")]:
            e = t[name]["own"] if "own" in t[name] else t[name]
            print(f"   {name:<52} {a(e)}")
    if "dtheta" in ex:
        print(f"══ |Δθ| між сусідніми відліками: середнє {ex['dtheta']['mean']:.4f}, медіана {ex['dtheta']['median']:.4f} рад ══")
    if "kstar" in ex:
        print("\n══ Правило k*: відношення Фішера (спектр) без шуму від k; проріджування ×1 / ×2 / ×4 ══")
        ks = ex["kstar"]["by_dec"]["1"]["k"]
        print("   k     " + " ".join(f"{k:>7d}" for k in ks))
        for d, r in ex["kstar"]["by_dec"].items():
            print(f"   ×{d:<5}" + " ".join(f"{f:7.4f}" for f in r["fisher"]) + f"   (медіана Δθ {r['dtheta_median']:.4f})")
    if "excise_thr" in ex:
        print("\n══ Вирізання з різним порогом, k = 0, складні завади (поріг ×6 — в основній таблиці) ══")
        for thr, r in ex["excise_thr"].items():
            print(f"   ×{thr:<4} LDA {a(r['LDA']['all'])}   кор. приймач {a(r['corr']['all'])}")
    if "boost" in ex:
        print("\n══ Градієнтний бустинг проти LDA на тих самих ознаках, білий шум (усі ВСШ) ══")
        for key, r in ex["boost"].items():
            print(f"   {key:<14} бустинг {a(r['boost']['all'])}   LDA {a(cls[key]['LDA']['all']) if key in cls else '—'}")
    if "newreal" in ex:
        accs = np.array([e["acc"] for e in ex["newreal"]["acc"]])
        print(f"\n══ Кор. приймач, нові еталони: 90 % при {np.interp(0.9, accs, ex['newreal']['snr']):.1f} дБ ══")
    if "lyapunov" in ex:
        print(f"══ Старший показник Ляпунова обраних α: мін {ex['lyapunov']['min']:.3f}, "
              f"середній {ex['lyapunov']['mean']:.3f} ══")
    if "sensitivity" in ex:
        s = ex["sensitivity"]
        print("══ Чутливість до ПУ (|ρ|) ══  " + "  ".join(
            f"Δ={d:g}: k0 {a0:.3f}, k20 {a20:.3f}" for d, a0, a20 in zip(s["deltas"], s["k0"], s["k20"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["nets", "classical", "extra", "lyap", "ldak", "spread", "shuffle", "stats", "robust", "report"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    cm.setup(a.fast)
    t0 = time.time()
    if "nets" in a.parts:
        part_nets()
    if "classical" in a.parts:
        part_classical()
    if "extra" in a.parts:
        part_extra(a.workers)
    if "lyap" in a.parts:
        part_lyap()
    if "ldak" in a.parts:
        part_ldak(a.workers)
    if "spread" in a.parts:
        part_spread()
    if "shuffle" in a.parts:
        part_shuffle()
    if "stats" in a.parts:
        part_stats()
    if "robust" in a.parts:
        part_robust(a.workers)
    if "report" in a.parts:
        part_report()
    print(f"\nОцінювання завершено за {(time.time() - t0) / 60:.1f} хв")


if __name__ == "__main__":
    main()
