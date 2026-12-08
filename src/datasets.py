"""Generate all training and test sets (existing files are skipped).

Training sets: z-normalized samples (float16); SNR drawn from [-10, -3] dB for 60% and from [-3, 10] dB
for 40% of the examples. Test sets: raw samples (float32), C["test_per_snr"] signals for each test SNR.
File names: train_{new|fixed}_k{k}_{awgn|complex}_n{n}.npz and test_{new|fixed}_k{k}_{awgn|complex}.npz.
SHA-256 checksums of all sets are written to datasets_sha256.json.
Output folder: LPI_DATA if set, otherwise the results folder.

Usage:  python datasets.py --workers 8   (full run)
        python datasets.py --fast        (quick check)
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

import common as cm
from common import C, D

K_ALL = [0, 5, 10, 15, 20]
N_MAIN = 700

TRAIN = ([(True, k, "awgn", N_MAIN) for k in K_ALL]
         + [(True, k, "complex", N_MAIN) for k in K_ALL]
         + [(False, k, noise, N_MAIN) for noise in ("awgn", "complex") for k in K_ALL])
TEST = ([(True, k, "awgn") for k in K_ALL] + [(True, k, "complex") for k in K_ALL]
        + [(False, k, noise) for noise in ("awgn", "complex") for k in K_ALL])


def ic_name(new_ic):
    return "new" if new_ic else "fixed"


def train_name(new_ic, k, noise, n):
    return f"train_{ic_name(new_ic)}_k{k}_{noise}_n{n}"


def test_name(new_ic, k, noise):
    return f"test_{ic_name(new_ic)}_k{k}_{noise}"


def scale_n(n):
    return max(4, n // 25) if cm.IS_FAST else n


def _train_worker(args):
    new_ic, k, noise, n, cls = args
    rng = cm.rng_for("train", ic_name(new_ic), k, noise, cls)
    n_low = int(0.6 * n)
    snr = np.concatenate([rng.uniform(-10, -3, n_low), rng.uniform(-3, 10, n - n_low)])
    H = cm.signals(k, cls, n, rng, new_ic)
    R = cm.zscore(cm.NOISE[noise](H, snr, rng)).astype(np.float16)
    return cls, R, snr.astype(np.float32)


def _test_worker(args):
    new_ic, k, noise, si = args
    rng = cm.rng_for("test", ic_name(new_ic), k, noise, si)
    m = C["test_per_snr"]
    y = rng.integers(0, C["n_classes"], m)
    H = cm.signals(k, y, m, rng, new_ic)
    return si, cm.NOISE[noise](H, cm.SNR_TEST[si], rng).astype(np.float32), y


def make_train(pool, new_ic, k, noise, n):
    n = scale_n(n)
    path = D(train_name(new_ic, k, noise, n) + ".npz")
    if os.path.exists(path):
        return
    Nc = C["n_classes"]
    R = np.empty((Nc * n, cm.N_SIG), np.float16)
    snr = np.empty(Nc * n, np.float32)
    jobs = [(new_ic, k, noise, n, c) for c in range(Nc)]
    for cls, Rc, s in cm.tqdm(pool.imap_unordered(_train_worker, jobs), total=Nc,
                              desc=train_name(new_ic, k, noise, n)):
        R[cls * n:(cls + 1) * n], snr[cls * n:(cls + 1) * n] = Rc, s
    cm.save_npz_atomic(path, R=R, y=np.repeat(np.arange(Nc), n), snr=snr)


def make_test(pool, new_ic, k, noise):
    path = D(test_name(new_ic, k, noise) + ".npz")
    if os.path.exists(path):
        return
    S, m = len(cm.SNR_TEST), C["test_per_snr"]
    R = np.empty((S * m, cm.N_SIG), np.float32)
    y = np.empty(S * m, np.int64)
    for si, Rs, ys in pool.imap_unordered(_test_worker, [(new_ic, k, noise, i) for i in range(S)]):
        R[si * m:(si + 1) * m], y[si * m:(si + 1) * m] = Rs, ys
    cm.save_npz_atomic(path, R=R, y=y, snr=np.repeat(np.array(cm.SNR_TEST, np.float32), m))


def load_train(new_ic, k, noise, n):
    n = scale_n(n)
    path = D(train_name(new_ic, k, noise, n) + ".npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["R"], d["y"], d["snr"]
    raise FileNotFoundError(f"немає набору {train_name(new_ic, k, noise, n)} — запустіть datasets.py")


def load_test(new_ic, k, noise):
    d = np.load(D(test_name(new_ic, k, noise) + ".npz"))
    return d["R"].astype(np.float64), d["y"], d["snr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    cm.setup(a.fast)
    t0 = time.time()
    for k in K_ALL:
        cm.fixed_refs(k)
    with Pool(a.workers, initializer=cm.init_worker, initargs=(cm.IS_FAST,)) as pool:
        for spec in TRAIN:
            make_train(pool, *spec)
        for spec in TEST:
            make_test(pool, *spec)
    import hashlib
    sums = {}
    for spec in TRAIN:
        sums[train_name(*spec[:3], scale_n(spec[3]))] = None
    for spec in TEST:
        sums[test_name(*spec)] = None
    for name in sums:
        h = hashlib.sha256()
        with open(D(name + ".npz"), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        sums[name] = h.hexdigest()
    cm.save_json("datasets_sha256.json", sums)
    print(f"Набори готові за {(time.time() - t0) / 60:.1f} хв, папка {C['out_dir']}; "
          f"контрольні суми — у datasets_sha256.json")


if __name__ == "__main__":
    main()
