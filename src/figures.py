"""Figures 1-5 of the article from res_*.json, with English labels, in the same layout as in the article.

Saved to the results folder as Figure_1 ... Figure_5 (.png at 300 dpi and .pdf):
  Figure_1  signal fragments and spectra of two classes at k = 0, 5, 20
  Figure_2  1D-CNN architecture
  Figure_3  accuracy on new realizations versus logistic-map iterations k
  Figure_4  representative results in composite interference
  Figure_5  known-reference classification in white noise at k = 20

Usage:  python figures.py   (or --fast)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy.signal import welch

import common as cm
from common import P
import datasets as ds
import train as tr

EN = [("Кореляційний приймач", "Correlation receiver"), ("Кор. приймач", "Corr. receiver"), ("еталони u₀", "references u₀"), ("з вирізанням", "with excision"), ("вирізання", "excision"),
      ("LDA (ознаки)", "LDA (features)"), ("усі ВСШ", "all SNRs"), ("+10 дБ", "+10 dB"),
      ("Випадковий вибір", "Chance level"), ("Кількість ітерацій k", "Number of iterations k"),
      ("Точність класифікації", "Classification accuracy"), ("(а) Білий шум", "(a) White noise"),
      ("(б) Складна завадова обстановка", "(b) Complex interference environment"),
      ("(а) ПУ невідомі", "(a) Unknown ICs"), ("(б) ПУ невідомі", "(b) Unknown ICs"),
      ("(в) Сигнал відомий", "(c) Known signal"),
      ("ВСШ (щодо теплового шуму), дБ", "SNR (relative to thermal noise), dB"),
      ("ВСШ на відлік, дБ", "SNR per sample, dB"), ("Межа (8)", "Bound (8)"),
      ("Нормована частота", "Normalized frequency"), ("СГП (норм.)", "PSD (norm.)"),
      ("Вхід: Z-нормовані відліки", "Input: z-normalized samples"), ("ядро", "kernel"),
      ("фільтрів", "filters"), ("крок", "stride"), ("Глобальні середнє і максимум", "Global average and max pooling"),
      ("Dropout 0,3 + лінійний шар", "Dropout 0.3 + linear layer"),
      ("Softmax → імовірності 100 класів", "Softmax → probabilities of 100 classes")]


def _savefig(path, **kw):
    for t in plt.gcf().findobj(matplotlib.text.Text):
        txt = t.get_text()
        for a, b in EN:
            txt = txt.replace(a, b)
        t.set_text(txt)
    plt.savefig(path, **kw)
    if path.endswith(".png"):
        plt.savefig(path[:-4] + ".pdf", **{k: v for k, v in kw.items() if k != "dpi"})

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "legend.fontsize": 6.3})
COL = {"gru": "C2", "cnn1d": "C3", "resnet": "C1", "LDA": "C0", "LDA + вирізання": "C0",
       "Кор. приймач (u0)": "C7", "Кор. приймач (u0) + вирізання": "C7",
       "Кор. приймач": "C7", "Кор. приймач + вирізання": "C7"}
NAME = {"gru": "GRU", "cnn1d": "1D-CNN", "resnet": "ChaosResNet-L"}


def snr_curve(e):
    return [e[f"{s:g}"]["acc"] for s in cm.SNR_TEST]


def fig_signal():
    a1, a2 = cm.alphas()[len(cm.alphas()) // 10], cm.alphas()[-len(cm.alphas()) // 5]
    x1, x2 = cm.chua(np.array([a1, a2]), np.tile(cm.IC0, (2, 1)))
    fig, ax = plt.subplots(2, 3, figsize=(8.4, 3.1))
    for j, k in enumerate((0, 5, 20)):
        h1, h2 = cm.logistic(x1, k), cm.logistic(x2, k)
        ax[0, j].plot(h1[:400], lw=0.8, color="C0")
        ax[0, j].set_title(f"k = {k}")
        ax[0, j].set_ylim(-0.05, 1.05)
        ax[0, j].set_xlabel("n")
        for h, c, lab in ((h1, "C0", f"α = {a1:.2f}"), (h2, "C3", f"α = {a2:.2f}")):
            f, p = welch(h - h.mean(), nperseg=256)
            ax[1, j].semilogy(f, p / p.max(), lw=1, color=c, label=lab)
        ax[1, j].set_xlabel("Нормована частота")
        ax[1, j].set_ylim(1e-6, 2)
        ax[1, j].grid(ls=":", alpha=0.5)
        ax[1, j].legend(fontsize=6)
    ax[0, 0].set_ylabel("sᵢ[n]")
    ax[1, 0].set_ylabel("СГП (норм.)")
    plt.tight_layout()
    _savefig(P("Figure_1.png"), dpi=300, bbox_inches="tight")
    plt.close()


def fig_arch():
    B = [("Вхід: Z-нормовані відліки, 1 × 3000", "#e8e8e8")]
    for k, c, L in ((7, 32, 1500), (5, 64, 750), (5, 128, 375), (3, 128, 188), (3, 256, 94), (3, 256, 47)):
        B.append((f"Conv1D: ядро {k}, {c} фільтрів, крок 2; BN; ReLU → {c} × {L}", "#cfe2f3"))
    B += [("Глобальні середнє і максимум → 512", "#fde9c9"),
          ("Dropout 0,3 + лінійний шар 512 → 100", "#fde9c9"),
          ("Softmax → імовірності 100 класів", "#d9ead3")]
    H = 0.62
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    n = len(B)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, n)
    ax.axis("off")
    for i, (t, c) in enumerate(B):
        y = n - 1 - i
        ax.add_patch(FancyBboxPatch((0.02, y), 0.96, H, boxstyle="round,pad=0.005,rounding_size=0.03",
                                    fc=c, ec="0.35", lw=0.6))
        ax.text(0.5, y + H / 2, t, ha="center", va="center", fontsize=5.6)
        if i < n - 1:
            ax.annotate("", xy=(0.5, y - 1 + H + 0.02), xytext=(0.5, y - 0.02),
                        arrowprops=dict(arrowstyle="-|>", lw=0.6, mutation_scale=5, color="0.3"))
    _savefig(P("Figure_2.png"), dpi=300, bbox_inches="tight")
    plt.close()


def _net_stats(nets, arch, k, noise, key):
    v = [nets[r["tag"]]["own"][key]["acc"] for r in tr.RUNS
         if r["arch"] == arch and r["new_ic"] and r["k"] == k and r["noise"] == noise
         and r["n"] == ds.N_MAIN and r["tag"] in nets]
    return (np.mean(v), min(v), max(v)) if v else (np.nan,) * 3


CHANCE = 100.0 / cm.C["n_classes"]

CLS = {
    "Кор. приймач (u0)": ("^-.", "C7", "Correlation"),
    "Кор. приймач": ("^-.", "C7", "Correlation"),
    "LDA": ("s:", "C0", "LDA"),
    "LDA + вирізання": ("s--", "C0", "LDA + excision"),
    "Кор. приймач (u0) + вирізання": ("v--", "C7", "Correlation + excision"),
    "Кор. приймач + вирізання": ("v--", "C7", "Correlation + excision"),
}


def _legend(fig, axes, order, ncol=2):
    seen = {}
    for a in np.ravel(axes):
        for h, l in zip(*a.get_legend_handles_labels()):
            seen.setdefault(l, h)
    keys = [l for l in order if l in seen]
    fig.legend([seen[l] for l in keys], keys, loc="lower center", ncol=ncol, fontsize=6.5, frameon=False)


def fig_ksweep(nets, cls):
    K = ds.K_ALL
    fig, ax = plt.subplots(2, 1, figsize=(4.6, 5.6), sharex=True, sharey=True)
    for a, noise, title in ((ax[0], "awgn", "(a) White noise"), (ax[1], "complex", "(b) Composite interference")):
        for meth in ("Кор. приймач (u0)", "LDA"):
            fmt, c, lab = CLS[meth]
            v = [100 * cls.get(f"new_k{k}_{noise}", {}).get(meth, {}).get("all", {}).get("acc", np.nan) for k in K]
            a.plot(K, v, fmt, color=c, lw=0.9, ms=3, label=f"{lab}, all SNRs")
        a.axhline(CHANCE, color="k", ls=":", lw=0.8, label="Chance level")
        for arch in ("gru", "cnn1d"):
            for key, ls, suffix in (("all", "-", "all SNRs"), ("10", "--", "+10 dB")):
                m = 100 * np.array([_net_stats(nets, arch, k, noise, key) for k in K])
                err = np.clip([m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]], 0, None)
                a.errorbar(K, m[:, 0], yerr=err, fmt="o" + ls, color=COL[arch], lw=1.2, ms=3,
                           capsize=2.5, label=f"{NAME[arch]}, {suffix}")
        a.set_title(title, loc="left", fontsize=8)
        a.set_ylabel("Accuracy (%)")
        a.grid(ls=":", alpha=0.5)
    ax[1].set_xticks(K)
    ax[1].set_xlabel("Logistic-map iterations, k")
    ax[0].set_ylim(-2, max(62, ax[0].get_ylim()[1]))
    plt.tight_layout(rect=(0, 0.13, 1, 1))
    _legend(fig, ax, ["Correlation, all SNRs", "LDA, all SNRs", "Chance level", "GRU, all SNRs",
                      "GRU, +10 dB", "1D-CNN, all SNRs", "1D-CNN, +10 dB"])
    _savefig(P("Figure_3.png"), dpi=300, bbox_inches="tight")
    plt.close()


def fig_regimes(nets, cls):
    S = cm.SNR_TEST
    panels = [((True, 0), "(a) New realizations, k = 0", 25),
              ((True, 20), "(b) New realizations, k = 20", 5),
              ((False, 20), "(c) Repeated realization, k = 20", 100)]
    fig, ax = plt.subplots(3, 1, figsize=(4.6, 6.6), sharex=True)
    for a, ((new_ic, k), title, ymax) in zip(ax, panels):
        for arch in ("gru", "cnn1d"):
            for r in tr.RUNS:
                if (r["arch"] == arch and r["new_ic"] == new_ic and r["k"] == k and r["noise"] == "complex"
                        and r["seed"] == 0 and r["tag"] in nets):
                    a.plot(S, 100 * np.array(snr_curve(nets[r["tag"]]["own"])), "o-", color=COL[arch],
                           lw=1.3, ms=3, label=NAME[arch])
        res = cls.get(f"new_k{k}_complex" if new_ic else "fixed_k20_complex", {})
        for meth, (fmt, c, lab) in CLS.items():
            if meth in res:
                a.plot(S, 100 * np.array(snr_curve(res[meth])), fmt, color=c, lw=0.9, ms=3, label=lab)
        a.axhline(CHANCE, color="k", ls=":", lw=0.8, label="Chance level")
        a.set_ylim(0, ymax)
        a.set_title(title, loc="left", fontsize=8)
        a.set_ylabel("Accuracy (%)")
        a.grid(ls=":", alpha=0.5)
    ax[2].set_xticks(S)
    ax[2].set_xlabel("SNR relative to thermal noise (dB)")
    plt.tight_layout(rect=(0, 0.1, 1, 1))
    _legend(fig, ax, ["GRU", "1D-CNN", "LDA", "Correlation", "LDA + excision", "Correlation + excision",
                      "Chance level"])
    _savefig(P("Figure_4.png"), dpi=300, bbox_inches="tight")
    plt.close()


def fig_known(nets, ex):
    fig, a = plt.subplots(figsize=(3.6, 2.6))
    if "newreal" in ex:
        nr = ex["newreal"]
        a.plot(nr["snr"], [e["acc"] for e in nr["acc"]], "s-", ms=2.5, lw=1.3, color="C7", label="Кореляційний приймач (7)")
        a.plot(nr["snr"], nr["bound"], "k--", lw=1, label="Межа (8)")
    for arch in ("resnet", "cnn1d"):
        t = f"{arch}_fixed_k20_awgn_n{ds.N_MAIN}_s0"
        if t in nets:
            e = nets[t]["own"]
            a.plot(cm.SNR_TEST, snr_curve(e), "o-", ms=2.5, lw=1.3, color=COL[arch], label=NAME[arch])
            a.fill_between(cm.SNR_TEST, [e[f"{s:g}"]["ci_lo"] for s in cm.SNR_TEST],
                           [e[f"{s:g}"]["ci_hi"] for s in cm.SNR_TEST], color=COL[arch], alpha=0.15)
    a.axhline(1 / cm.C["n_classes"], color="gray", ls=":", lw=1)
    a.set_xlim(-30.5, 10.5)
    a.set_ylim(-0.03, 1.05)
    a.set_xlabel("ВСШ на відлік, дБ")
    a.set_ylabel("Точність класифікації")
    a.grid(ls=":", alpha=0.5)
    a.legend(loc="lower right", fontsize=5.8)
    plt.tight_layout()
    _savefig(P("Figure_5.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    cm.setup(a.fast)
    nets, cls, ex = cm.load_json("res_nets.json"), cm.load_json("res_classical.json"), cm.load_json("res_extra.json")
    fig_signal()
    fig_arch()
    fig_ksweep(nets, cls)
    fig_regimes(nets, cls)
    fig_known(nets, ex)
    print(f"Figures 1-5 saved to {cm.C['out_dir']}")


if __name__ == "__main__":
    main()
