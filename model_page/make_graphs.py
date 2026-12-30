"""The graphs of the model page, from the saved logs and answers. No test sentence is written on them.

    python -X utf8 model_page/make_graphs.py        # -> graphs/*.png, graphs/overfitting.csv
"""
import csv
import json
import math
import re
import sys
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).parent
G, BUILD = HERE.parent / "graphs", HERE.parent
sys.path.insert(0, str(BUILD))
import yaqin_listen_test as listen
from yaqin_train import OUT, read, right

BLUE, ORANGE, AQUA, INK, SOFT, GRID, PALE = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6", "#a9cbf4"
plt.rcParams.update({"font.family": ["Segoe UI"], "font.size": 12, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": "#bdbdbd",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "xtick.major.size": 0, "ytick.major.size": 0, "lines.solid_capstyle": "round"})
PCT = FuncFormatter(lambda v, _: f"{v:.0f}%")
TESTS = ("hand", "hand2", "hand3")


def figure(title, sub, height, *grid, **k):
    """A picture 9 inches wide: title and one line under it, then the plots."""
    fig, ax = plt.subplots(*(grid or (1, 1)), figsize=(9, height), **k)
    fig.text(0.02, 1 - 0.32 / height, title, fontsize=17, weight="semibold", va="center")
    fig.text(0.02, 1 - 0.64 / height, sub, fontsize=11.5, color=SOFT, va="center")
    return fig, ax


def save(fig, name, height, bottom=0.55, left=0.09, right_=0.97, top=1.1, **k):
    fig.subplots_adjust(left=left, right=right_, top=1 - top / height, bottom=bottom / height, **k)
    fig.savefig(G / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)


def table(name):
    return list(csv.DictReader((G / f"{name}.csv").open(encoding="utf-8")))


def answers(version, tests, kind=None):
    return [r for t in tests for r in read(OUT / f"{t}_{version}.jsonl") if kind in (None, r["kind"])]


def count(version, tests, kind=None):
    rows = answers(version, tests, kind)
    return sum(map(right, rows)), len(rows)


def learning():
    names = [("sft1", "Training 1", "21,068 rows, read twice"), ("sft2", "Training 2", "28,029 rows, more varied"), ("v3a", "Training 3, version A", "31,348 rows, read twice"),
             ("v3b", "Version B", "same rows, steps half as big"), ("v3c", "Version C", "same rows, read once"), ("v3d", "Version D", "short, rare replies 3 times")]
    rows, h = table("learning"), 6.6
    fig, axes = figure("The learning phase of the 6 trainings", "Loss: how wrong the model is on the rows it trains on. Lower is better, each line of the grid is 10 times lower.", h, 2, 3, sharex=True, sharey=True)
    for ax, (v, title, sub) in zip(axes.flat, names, strict=True):
        x = [int(r["step"]) for r in rows if r["version"] == v]
        y = np.array([float(r["loss"]) for r in rows if r["version"] == v])
        smooth = [np.exp(np.log(np.maximum(y[max(0, i - 5):i + 6], 1e-4)).mean()) for i in range(len(y))]
        ax.plot(x, y, color=PALE, lw=0.9)
        ax.plot(x, smooth, color=BLUE, lw=2)
        ax.set_yscale("log")
        ax.set_ylim(2e-4, 1)
        ax.set_yticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
        ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=12.5, weight="semibold", color=INK, pad=20)
        ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=10.5, color=SOFT)
        if v != "v3c":
            ax.axvline(x[-1] / 2, color=SOFT, lw=1, ls=(0, (4, 3)))
            ax.text(x[-1] / 2 + 60, 0.5, "second\nreading", fontsize=9.5, color=SOFT, va="center")
    for ax in axes[1]:
        ax.set_xticks([0, 2000, 4000], ["0", "2,000", "4,000"])
        ax.set_xlabel("steps (16 rows each)")
    save(fig, "1_learning", h, bottom=0.7, top=1.55, hspace=0.42, wspace=0.12, left=0.075)


def versions():
    names = [("base", "Untrained", "Qwen3.5-2B as downloaded"), ("sft1", "Training 1", "21,068 rows"), ("sft2", "Training 2", "28,029 rows, more varied"), ("v3a", "Training 3, version A", "31,348 rows"),
             ("v3b", "Version B", "steps half as big"), ("v3c", "Version C", "rows read once"), ("v3d", "Version D", "short, rare replies 3 times"), ("g3a", "A + GRPO", "practice with rewards, dropped"),
             ("blend", "A, B, C, D blended", "average of the 4"), ("cal", "Blend + calibration", "the published model")]
    h = 6.9
    fig, axes = figure("What each training added", "Right answers on 289 written sentences the model never saw, made by another AI than the training rows.", h, 1, 2, sharey=True, width_ratios=[3, 2])
    for ax, kind, title in zip(axes, ("call", "number"), ("Replies to the call, out of 192", "Number sentences, out of 97"), strict=True):
        got = [count(v, TESTS, kind) for v, *_ in names]
        assert {n for _, n in got} == {192 if kind == "call" else 97}
        ax.barh(range(len(names)), [k for k, _ in got], height=0.62, color=[BLUE if v == "cal" else PALE for v, *_ in names])
        for i, (k, n) in enumerate(got):
            ax.text(k + n * 0.012, i, str(k), va="center", weight="semibold" if names[i][0] == "cal" else "normal", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.set_title(title, loc="left", fontsize=12.5, weight="semibold", pad=24)
        ax.set_xlim(0, got[0][1] * 1.02)
        ax.grid(False)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    axes[0].axvline(134, color=SOFT, lw=1.3, ls=(0, (4, 3)))
    axes[0].text(134, -0.62, "simple word counting: 134", ha="center", fontsize=10, color=SOFT)
    axes[0].set_ylim(len(names) - 0.5, -0.5)
    axes[0].set_yticks(range(len(names)), [""] * len(names))
    for i, (v, a, b) in enumerate(names):
        axes[0].text(-5, i - 0.16, a, ha="right", va="center", weight="semibold" if v == "cal" else "normal")
        axes[0].text(-5, i + 0.22, b, ha="right", va="center", fontsize=10, color=SOFT)
    save(fig, "2_versions", h, bottom=0.2, left=0.27, top=1.5, wspace=0.08)


def overfitting():
    files = sorted((HERE / "watch").glob("[0-9]*.json"))
    groups = [("Rows it trains on", ("seen",), ORANGE), ("New rows, same writer", ("same writer",), AQUA), ("New sentences, another writer", TESTS, BLUE)]
    out = []
    for f in files:
        rows = json.loads(f.read_text(encoding="utf-8"))
        for title, sets, _ in groups:
            xs = [r for r in rows if r["set"] in sets]
            calls = [r for r in xs if r["kind"] == "call"]
            loss = sum(-math.log(max(r["p"][r["truth"]], 1e-4)) for r in calls) / len(calls)
            out.append({"step": int(f.stem), "sentences": title, "right_percent": round(100 * sum(map(right, xs)) / len(xs), 1), "loss": round(loss, 4), "count": len(xs)})
    with (G / "overfitting.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, out[0])
        w.writeheader()
        w.writerows(out)
    h = 5.2
    fig, axes = figure("Does it learn, or only learn by heart?", "Training 3, version A, done once more and tested 13 times on the way. The gap between the lines is the overfitting.", h, 1, 2)
    for title, _, c in groups:
        xs = [r for r in out if r["sentences"] == title]
        for ax, k in zip(axes, ("right_percent", "loss"), strict=True):
            ax.plot([r["step"] for r in xs], [r[k] for r in xs], color=c, lw=2, marker="o", ms=6, mec="white", mew=1.2, label=title, clip_on=False)
    axes[0].yaxis.set_major_formatter(PCT)
    axes[0].set_ylim(0, 100)
    axes[1].set_ylim(0, None)
    axes[0].set_title("Right answers", loc="left", fontsize=12.5, weight="semibold")
    axes[1].set_title("Loss on the call replies (lower is better)", loc="left", fontsize=12.5, weight="semibold")
    for ax in axes:
        ax.set_xticks([0, 1000, 2000, 3000, 4000], ["0", "1,000", "2,000", "3,000", "4,000"])
        ax.set_xlabel("steps (16 rows each)")
        ax.axvline(1960, color=SOFT, lw=1, ls=(0, (4, 3)))
    axes[1].text(2020, axes[1].get_ylim()[1] * 0.97, "second reading starts", fontsize=9.5, color=SOFT, va="top")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0))
    save(fig, "3_overfitting", h, bottom=1.05, top=1.35, wspace=0.18, left=0.07)
    return out


def grpo():
    h, rows = 4.3, table("grpo")
    before, after = count("v3a", TESTS)[0], count("g3a", TESTS)[0]
    fig, (a, b) = figure("GRPO: better at practice, not on new sentences", "60 steps of trying 8 answers and being rewarded by code, starting from version A. This is why it was dropped.", h, 1, 2, width_ratios=[3, 2])
    a.plot([int(r["step"]) for r in rows], [float(r["reward"]) for r in rows], color=ORANGE, lw=2, marker="o", ms=7, mec="white", mew=1.2)
    a.set_title("Reward on the practice sentences (best is 1)", loc="left", fontsize=12.5, weight="semibold")
    a.set_ylim(0, 1.02)
    a.set_xlabel("GRPO steps")
    for r in (rows[0], rows[-1]):
        a.text(int(r["step"]), float(r["reward"]) - 0.09, f"{float(r['reward']):.2f}", ha="center")
    b.bar([0, 1], [before, after], width=0.5, color=[PALE, BLUE])
    for i, k in enumerate((before, after)):
        b.text(i, k + 5, str(k), ha="center", weight="semibold")
    b.set_xticks([0, 1], ["before GRPO", "after GRPO"])
    b.set_ylim(0, 289)
    b.set_yticks([0, 100, 200, 289])
    b.grid(axis="x", visible=False)
    b.set_title("Right on 289 new sentences", loc="left", fontsize=12.5, weight="semibold")
    save(fig, "4_grpo", h, bottom=0.65, top=1.35, wspace=0.2, left=0.07)


def tests():
    def percent(version, test):
        rows = [r for r in answers(version, (test,)) if r["kind"] in ("call", "number")]
        return 100 * sum(map(right, rows)) / len(rows)
    rows = [("Same writer as the training rows", "sentences kept apart, too easy", "score"), ("Test 1", "68 sentences, another writer", "hand"), ("Test 2", "103 sentences, another writer", "hand2"),
            ("Test 3", "118 sentences, another writer", "hand3")]
    got = [(a, b, percent("sft1", t), percent("cal", t)) for a, b, t in rows]
    got.append(("A real voice, through a phone", "40 answers, heard by Sirocco", None, 100 * 33 / 40))
    print("tests", [(a, x and round(x, 1), round(y, 1)) for a, _, x, y in got])
    h = 5.2
    fig, ax = figure("Five tests, from too easy to a real voice", "Right answers. The first line looks almost perfect because the same AI wrote the training rows: don't trust it alone.", h)
    for i, (a, b, x, y) in enumerate(got):
        if x is not None:
            ax.plot([x, y], [i, i], color="#cfcfcf", lw=2, zorder=1)
            ax.scatter(x, i, s=95, color=ORANGE, edgecolor="white", lw=1.5, zorder=2, label="Training 1" if i == 0 else None)
            ax.text(x - 1.4, i, f"{x:.0f}%", ha="right", va="center", color=SOFT)
        ax.scatter(y, i, s=95, color=BLUE, edgecolor="white", lw=1.5, zorder=3, label="Published model" if i == 0 else None)
        ax.text(y + 1.4, i, f"{y:.0f}%" if x else "33 of 40", va="center", weight="semibold")
        ax.text(48.5, i - 0.15, a, ha="right", va="center")
        ax.text(48.5, i + 0.2, b, ha="right", va="center", fontsize=10, color=SOFT)
    ax.set_xlim(50, 103)
    ax.set_xticks(range(50, 101, 10))
    ax.xaxis.set_major_formatter(PCT)
    ax.set_yticks([])
    ax.set_ylim(len(got) - 0.5, -0.5)
    ax.spines["left"].set_visible(False)
    fig.legend(loc="lower right", ncol=2, frameon=False, bbox_to_anchor=(0.98, 0))
    save(fig, "5_tests", h, bottom=0.85, left=0.31, top=1.05)


def calibration():
    h = 5.4
    fig, ax = figure("When it says 80%, is it right 80% of the time?", "How often it was right, by how sure it said it was. 113 call replies from tests 1 and 2, in 3 groups.", h)
    ax.plot([0.3, 1], [0.3, 1], color=SOFT, lw=1.4, ls=(0, (5, 4)))
    ax.text(0.6, 0.62, "perfectly honest", rotation=45, transform_rotates_text=True, fontsize=10.5, color=SOFT, ha="center", rotation_mode="anchor")
    for v, heat, c, name in (("sft1", 1, ORANGE, "Training 1"), ("cal", 1.45, BLUE, "Published model")):
        pts = []
        for r in answers(v, TESTS[:2], "call"):
            p = np.array(list(r["p"].values())) ** (1 / heat)
            pts.append(((p / p.sum()).max(), right(r)))
        pts = np.array(pts, float)
        bins = [pts[(pts[:, 0] >= lo) & (pts[:, 0] < hi)] for lo, hi in ((0, 0.6), (0.6, 0.9), (0.9, 1.01))]
        ax.plot([b[:, 0].mean() for b in bins], [b[:, 1].mean() for b in bins], color=c, lw=2, marker="o", ms=10, mec="white", mew=1.5, label=f"{name}: says {100 * pts[:, 0].mean():.0f}%, right {100 * pts[:, 1].mean():.0f}%", clip_on=False)
        for b, (dx, dy, side) in zip(bins, ((12, -4, "left"), (10, -16, "left"), (-14, 2, "right")) if v == "cal" else ((0, 12, "center"), (12, -12, "left"), (-14, -4, "right")), strict=True):
            ax.annotate(f"{len(b)} replies", (b[:, 0].mean(), b[:, 1].mean()), xytext=(dx, dy), textcoords="offset points", fontsize=10, color=SOFT, ha=side)
        print("calibration", v, [(len(b), round(b[:, 0].mean(), 2), round(b[:, 1].mean(), 2)) for b in bins])
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(0, 1.0)
    ax.tick_params(pad=8)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
    ax.set_xlabel("how sure the model said it was")
    ax.set_ylabel("how often it was right")
    ax.legend(loc="lower right", frameon=False, title="Under the dashed line = too sure of itself", alignment="left")
    save(fig, "6_confidence", h, bottom=0.7, top=1.1)


def sound():
    w = wave.open(str(HERE / "graphs_clip.wav"))
    rate, a = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768
    r = next(r for r in map(json.loads, (OUT / "listen" / "real.jsonl").open(encoding="utf-8")) if r["id"] == "doda_M1__doda_04957__01")
    said, h, end = r["parts"][0].split(), 5.6, len(a) / rate
    fig, (top, low) = figure("How Sirocco hears a sentence", "“It is your choice after all”, a real voice from the public DODa set. One word of five is heard wrong.", h, 2, 1, sharex=True, height_ratios=[1, 2.4])
    loud = np.abs(a[:len(a) // 80 * 80]).reshape(-1, 80).max(1)  # 5 ms each
    top.fill_between((np.arange(len(loud)) + 0.5) * 80 / rate, loud, -loud, color=BLUE, lw=0)
    top.set_ylabel("loudness")
    top.set_yticks([])
    top.grid(False)
    low.specgram(a, NFFT=512, Fs=rate, noverlap=400, cmap="viridis", vmin=-125, vmax=-45)
    low.set_ylim(0, 8000)
    low.set_yticks([0, 2000, 4000, 6000, 8000], ["0", "2", "4", "6", "8"])
    low.set_ylabel("pitch (kHz)")
    low.grid(False)
    low.set_xlim(0.02, end - 0.02)
    low.tick_params(pad=6)
    low.set_xlabel("seconds")
    for s, x in zip(said, r["words"], strict=True):
        mid, word = (x["start"] + x["end"]) / 2, x["word"].strip(".")
        top.text(mid, 1.42, s, transform=top.get_xaxis_transform(), ha="center", fontsize=14)
        top.text(mid, 1.1, word, transform=top.get_xaxis_transform(), ha="center", fontsize=14, weight="bold" if word != s else "normal",
                 bbox={"facecolor": "#fde3d5", "edgecolor": "none", "pad": 2} if word != s else None)
    for y, t in ((1.44, "said"), (1.12, "heard")):
        top.text(0.02, y, t, transform=top.get_xaxis_transform(), fontsize=11, color=SOFT)
    save(fig, "7_sirocco_sound", h, bottom=0.6, top=1.75, hspace=0.08, left=0.07)


def noise():
    def words(t):
        return re.sub(r"[^\w\s]", " ", re.sub("[أإآ]", "ا", re.sub(r"[ً-ْـ]", "", t)).replace("ى", "ي").replace("ة", "ه")).split()

    def distance(a, b):
        d = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            last, d[0] = d[0], i
            for j, z in enumerate(b, 1):
                last, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, last + (x != z))
        return d[-1]
    assert distance("a b c".split(), "a c".split()) == 1 and distance("a b".split(), "a x".split()) == 1
    said = {r["id"]: words(r["text"]) for r in listen.asks()}
    got, rows = {(a["id"], a["text"]): a for a in listen.rows_of("robots_answers")}, listen.rows_of("robots")
    wrong, ok = [0], [100 * count("cal", TESTS)[0] / 289]
    for db in listen.NOISE:
        rs = [(r["id"], r["heard"][0]["text"]) for r in rows if r["noise"] == db]
        assert len(rs) == 289
        wrong.append(100 * sum(distance(said[i], words(t)) for i, t in rs) / sum(len(said[i]) for i, _ in rs))
        ok.append(100 * sum(right(got[i, t]) for i, t in rs) / len(rs))
    print("noise", [round(x, 1) for x in wrong], [round(x, 1) for x in ok])
    h = 5.2
    fig, ax = figure("Sirocco mishears, Yaqin mostly still understands", "289 sentences read by 2 computer voices, phone sound, with people talking behind. Yaqin's model alone, one listen.", h)
    for y, c, name in ((ok, BLUE, "sentences Yaqin's model understands"), (wrong, ORANGE, "words Sirocco writes differently")):
        ax.plot(range(5), y, color=c, lw=2, marker="o", ms=9, mec="white", mew=1.5, label=name, clip_on=False)
        for i, v in enumerate(y):
            ax.annotate(f"{v:.0f}%", (i, v), xytext=(0, 10), textcoords="offset points", ha="center")
    ax.set_xticks(range(5), ["the text itself,\nno listening", "quiet", "people behind,\nmuch quieter\n(10 dB)", "people behind,\nquieter\n(5 dB)", "people behind,\nas loud as\nthe caller"])
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.25, 4.25)
    ax.tick_params(axis="x", pad=10)
    ax.yaxis.set_major_formatter(PCT)
    ax.grid(axis="x", visible=False)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0))
    save(fig, "8_sirocco_noise", h, bottom=1.5, top=1.05, left=0.07, right_=0.96)


if __name__ == "__main__":
    assert count("cal", TESTS) == (255, 289) and count("base", TESTS) == (44, 289)  # the numbers written on the page
    for f in (learning, versions, grpo, tests, calibration, sound, noise):
        f()
    if (HERE / "watch").exists():
        for r in overfitting():
            print(r)
