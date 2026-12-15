"""Recompute Tables 1-5, Figures 5-6 and the numerical checks in the text."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np

METHODS = ["meanteacher", "conss", "mpqc"]
NAMES = ["Mean Teacher", "CONSS", "MPQC-SSFA"]
GROUPS = [f"R{i}" for i in range(8)]
VARIANTS = [
    "Full framework",
    "Supervised, random initialization",
    "Basic pseudo-labels",
    "Without masked pretraining",
    "Without reliability control",
    "Without prototype components",
    "Without quantity control",
    "Unit training weights",
]
SEEDS = (17, 29, 43)
CLASSES = [f"C{i}" for i in range(6)]
HERE = Path(__file__).resolve().parent
COLORS = ["#15439a", "#4fa3df", "#d0e7ed", "#fff5a8", "#f59a3f", "#cf3434"]


def read_cm(file):
    cm = np.loadtxt(file, delimiter=",", skiprows=1, dtype=np.int64)
    if cm.shape != (6, 6) or np.any(cm < 0):
        raise ValueError(file)
    return cm


def metrics(cm):
    """Return percentages: mIoU, PA, MCA, then the six IoUs (true classes by row)."""
    hit = cm.diagonal()
    n = cm.sum(1)
    iou = hit / (n + cm.sum(0) - hit)
    return 100 * np.r_[iou.mean(), hit.sum() / cm.sum(), (hit / n).mean(), iou]


def pm(series):
    return [f"{m:.2f}+/-{s:.2f}" for m, s in zip(series.mean(0), series.std(0, ddof=0))]


def save(file, rows):
    with file.open("w", encoding="ascii", newline="") as f:
        csv.writer(f).writerows(rows)


def split_groups(folder):
    """Use the prepared manifest when given. Otherwise read the paper's indices."""
    if folder:
        d = json.loads(Path(folder).read_text())
        return {
            key: d[name + "_indices"]
            for key, name in zip("LUVG", ("labeled", "unlabeled", "validation", "guard"))
        }
    v, g = set(), set()
    for l, r in [(240, 259), (400, 419), (500, 519)]:
        v.update(range(l, r + 1))
        g.update(range(l - 8, l))
        g.update(range(r + 1, r + 9))
    known = {0, 2, 391, 551, 600}
    return dict(
        L=sorted(known), U=sorted(set(range(601)) - known - g - v), V=sorted(v), G=sorted(g)
    )


def tables(src, out, groups):
    counts = {k: len(v) for k, v in groups.items()}
    assert counts == dict(L=5, U=488, V=60, G=48)
    assert len(set().union(*groups.values())) == 601
    roles = [
        "Manual supervision and prototype construction",
        "Unlabeled training and post-training evaluation",
        "Validation and model selection",
        "Guard sections; excluded from training and evaluation",
    ]
    save(
        out / "Table1.csv",
        [
            ["Set", "Sections", "Role"],
            *[[k, v, role] for (k, v), role in zip(counts.items(), roles)],
        ],
    )
    series = {}
    true_counts = {}
    for method in METHODS + GROUPS + ["pretrained_control"]:
        for scope in ("U", "V"):
            if scope == "V" and method == "pretrained_control":
                continue
            rows = []
            for seed in SEEDS if method in METHODS else (17,):
                cm = read_cm(src / f"{method}_{seed}_{scope}.csv")
                assert cm.sum() == counts[scope] * 901 * 255
                assert np.array_equal(true_counts.setdefault(scope, cm.sum(1)), cm.sum(1))
                rows.append(metrics(cm))
            series[method, scope] = np.stack(rows)
    t2 = [["Method", "U mIoU", "U PA", "U MCA", "V mIoU", "V PA", "V MCA"]]
    for m, label in zip(METHODS, NAMES):
        t2.append([label, *pm(series[m, "U"][:, :3]), *pm(series[m, "V"][:, :3])])
    save(out / "Table2.csv", t2)
    frac = 100 * true_counts["U"] / true_counts["U"].sum()
    t3 = [["Class", "Pixel fraction", *NAMES]]
    for i, row in enumerate(zip(*(pm(series[m, "U"][:, 3:]) for m in METHODS))):
        t3.append([CLASSES[i], f"{frac[i]:.2f}", *row])
    save(out / "Table3.csv", t3)
    t4 = [["Group", "Configuration", "U mIoU", "U PA", "U MCA", "V mIoU", "Decrease (points)"]]
    t5 = [["Group", *CLASSES]]
    full = series["R0", "U"][0]
    for code, desc in zip(GROUPS, VARIANTS):
        u, v = series[code, "U"][0], series[code, "V"][0]
        delta = "-" if code == "R0" else f"{full[0]-u[0]:.2f}"
        t4.append([code, desc, *(f"{x:.2f}" for x in [*u[:3], v[0]]), delta])
        t5.append([code, *(f"{x:.2f}" for x in u[3:])])
    save(out / "Table4.csv", t4)
    save(out / "Table5.csv", t5)
    # The pretrained supervised control is discussed in prose only.
    dif = full - series["pretrained_control", "U"][0]
    print("R0 minus pretrained supervised control (mIoU, C5): %.2f, %.2f" % (dif[0], dif[-1]))
    for code in METHODS[:-1]:
        dif = series["mpqc", "U"].mean(0) - series[code, "U"].mean(0)
        print("MPQC-SSFA minus %s (mIoU, C5): %.2f, %.2f" % (code, dif[0], dif[-1]))
    for row in t2:
        print(" | ".join(row))
    file = src / "refresh.csv"
    if file.exists():
        lines = file.read_text().splitlines()[1:]
    else:
        lines = [
            line
            for key in ("R0", "R2", "R6")
            for line in (src / f"refresh_{key}.csv").read_text().splitlines()
        ]
    for name, epoch, accepted, total, c2 in csv.reader(lines):
        extra = f", C2 share {100*int(c2)/int(accepted):.2f}%" if c2 else ""
        print(f"{name} epoch {epoch}: coverage {100*int(accepted)/int(total):.2f}%{extra}")


def confusion(src, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4), layout="constrained")
    for ax, code, title in zip(axes, METHODS[::-1], NAMES[::-1]):
        cm = read_cm(src / f"{code}_17_U.csv")
        rows = cm * 100 / cm.sum(1, keepdims=True)
        im = ax.imshow(rows, cmap="Blues", vmin=0, vmax=100)
        for (i, j), x in np.ndenumerate(rows):
            ax.text(
                j,
                i,
                f"{x:.1f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if x > 55 else "black",
            )
        ax.set(
            xticks=range(6),
            yticks=range(6),
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            xlabel="Predicted class",
            ylabel="True class",
            title=title,
        )
        np.savetxt(out / f"Figure5_{code}.csv", rows, delimiter=",", fmt="%.1f")
    fig.colorbar(im, ax=axes, label="Row percentage")
    fig.savefig(out / "Figure5.png", dpi=300)
    plt.close(fig)


def read_image(file):
    rows = []
    for line in file.read_text().splitlines():
        entries = [tuple(map(int, pair.split(":"))) for pair in line.split()]
        values, lengths = zip(*entries)
        assert sum(lengths) == 901 and min(lengths) > 0 and 0 <= min(values) <= max(values) < 6
        rows.append(np.repeat(values, lengths))
    a = np.stack(rows)
    assert a.shape == (255, 901)
    return a


def sections(src, out, volume):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle, Patch

    cmap = ListedColormap(COLORS)
    data = np.load(volume / "full_seismic.npy", mmap_mode="r")
    labels = np.load(volume / "full_labels.npy", mmap_mode="r")
    fig, axes = plt.subplots(2, 5, figsize=(15, 7.7))
    # Display annotations reconstructed from the manuscript, in trace and sample indices.
    boxes = [
        [("A", 80, 185, 270, 70), ("B", 430, 185, 150, 70)],
        [("C", 40, 175, 320, 80), ("D", 580, 125, 220, 130)],
    ]
    stats = [["Inline", "Method", "mIoU", "C5 recall in B"]]
    for row, i in enumerate((340, 168)):
        truth = labels[i].T.astype(np.int64)
        preds = [read_image(src / f"{m}_{i}.txt") for m in METHODS[::-1]]
        for col, (ax, field, label) in enumerate(
            zip(
                axes[row],
                [data[i].T, truth, *preds],
                ["Seismic amplitude", "Ground truth", *NAMES[::-1]],
            )
        ):
            subtitle = " "
            if col == 0:
                a = np.percentile(np.abs(field), 99)
                ax.imshow(field, cmap="gray", vmin=-a, vmax=a, aspect="auto")
                ax.set_ylabel(f"Inline {i}\nTime sample")
            else:
                ax.imshow(
                    field, cmap=cmap, vmin=0, vmax=5, interpolation="nearest", aspect="auto"
                )
                ax.set_yticklabels([])
                for key, x, y, width, height in boxes[row]:
                    ax.add_patch(Rectangle((x, y), width, height, fill=False, ls="--", lw=1))
                    ax.text(x + 8, y + 20, key, weight="bold", backgroundcolor="white")
                if col > 1:
                    cm = np.bincount((6 * truth + field).ravel(), minlength=36).reshape(6, 6)
                    score = metrics(cm)[0]
                    subtitle = f"mIoU {score:.2f}%"
                    box = np.s_[185:255, 430:580]
                    if i == 340:
                        true5 = truth[box] == 5
                        r = 100 * (field[box][true5] == 5).mean()
                        print(f"Box B, {label}: {r:.2f}%")
                    stats.append([i, label, f"{score:.2f}", f"{r:.2f}" if i == 340 else ""])
            ax.set_title((label + "\n" if row == 0 else "") + subtitle, fontsize=11)
            ax.set_xticks([0, 300, 600, 900])
            ax.set_yticks([0, 100, 200, 254])
            if row:
                ax.set_xlabel("Crossline index")
    fig.legend(
        handles=[Patch(color=c, label=k) for k, c in zip(CLASSES, COLORS)],
        loc="lower center",
        ncol=6,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "Figure6.png", dpi=300)
    plt.close(fig)
    save(out / "Figure6.csv", stats)


def survey(volume, groups, out):
    """Replot the same orthogonal slices, inline 0 and the split diagrams."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, to_rgba_array
    from matplotlib.patches import Patch, Polygon
    from matplotlib.lines import Line2D

    cmap = ListedColormap(COLORS)
    if volume:
        x = np.load(volume / "full_seismic.npy", mmap_mode="r")
        y = np.load(volume / "full_labels.npy", mmap_mode="r")
        fig = plt.figure(figsize=(11, 7))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.85, 1])
        ax = fig.add_subplot(gs[0, :], projection="3d", proj_type="ortho")
        ax.set_box_aspect((9, 6, 3))
        ax.view_init(18, -68)

        def plane(i, j, k):
            # Decimate only the rendered 3-D schematic. Label slices use nearest samples.
            u, v, w = np.broadcast_arrays(i, j, k)
            ax.plot_surface(
                v,
                u,
                w,
                facecolors=to_rgba_array(COLORS)[y[u, v, w].astype(int)],
                shade=False,
                linewidth=0,
                rstride=1,
                cstride=1,
                antialiased=False,
            )

        il, xl, ts = np.arange(0, 601, 5), np.arange(0, 901, 5), np.arange(0, 255, 2)
        plane(il[:, None], xl, 254)
        for part in (xl[:91], xl[90:]):
            plane(300, part[None, :], ts[:, None])
        for part in (il[:61], il[60:]):
            plane(part[None, :], 450, ts[:, None])
        ax.set(
            xlabel="Crossline",
            ylabel="Inline",
            zlabel="Time sample",
            zlim=(254, 0),
            title="(a) Inline 300, crossline 450 and time sample 254",
        )
        names = [
            "Upper North Sea",
            "Middle North Sea",
            "Lower North Sea",
            "Chalk/Rijnland",
            "Scruff",
            "Zechstein",
        ]
        fig.legend(
            handles=[Patch(color=c, label=f"C{i}  {names[i]}") for i, c in enumerate(COLORS)],
            loc="upper right",
            bbox_to_anchor=(0.94, 0.8),
            frameon=False,
        )
        for k, title in enumerate(["(b) Seismic amplitude", "(c) Interpreted labels"]):
            ax = fig.add_subplot(gs[1, k])
            if k:
                ax.imshow(
                    y[0].T, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=5
                )
            else:
                lim = np.percentile(np.abs(x[0]), 99)
                ax.imshow(x[0].T, aspect="auto", cmap="gray", vmin=-lim, vmax=lim)
            ax.set(
                xlabel="Crossline index",
                ylabel="Time sample",
                title=title + " (inline 0)",
                xticks=[0, 300, 600, 900],
                yticks=[0, 100, 200, 254],
            )
        fig.tight_layout()
        fig.savefig(out / "Figure3.png", dpi=300)
        plt.close(fig)
    colors = dict(D="#f6eabe", G="#f6d8c5", V="#bcd8ec", L="#c64365")
    bands = np.full(601, "D")
    for key in ("G", "V"):
        bands[groups[key]] = key
    cut = np.r_[0, np.flatnonzero(bands[1:] != bands[:-1]) + 1, 601]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})

    def draw(points, key):
        a.add_patch(
            Polygon(
                points,
                facecolor=colors[key],
                hatch="//" if key == "G" else None,
                edgecolor="#546677",
                linewidth=0.45,
            )
        )

    def pos(i):
        return i * 0.36, i * 0.21 + 230

    for j, k in zip(cut, cut[1:]):
        label = bands[j]
        x, y0 = pos(j)
        z, y1 = pos(k)
        draw([(x, y0), (x + 900, y0), (z + 900, y1), (z, y1)], label)
        draw([(x + 900, y0), (x + 900, y0 - 230), (z + 900, y1 - 230), (z + 900, y1)], label)
        b.axhspan(
            j - 0.5,
            k - 0.5,
            facecolor=colors[label],
            edgecolor="#546677",
            lw=0.4,
            hatch="//" if label == "G" else None,
        )
        if label == "V":
            b.text(450, (j + k) / 2, f"V: {j}-{k-1}", ha="center", va="center", fontsize=8)
    draw([(0, 0), (900, 0), (900, 230), (0, 230)], "D")
    for i in groups["L"]:
        x, y0 = pos(i)
        a.plot([x, x + 900, x + 900], [y0, y0, y0 - 230], color=colors["L"], lw=1)
        b.axhline(i, color=colors["L"], lw=1)
    a.text(450, 115, "Training region D = L $\\cup$ U\n493 inlines", ha="center", va="center")
    a.text(450, -28, "901 crosslines", ha="center")
    a.text(-32, 115, "255 time samples", rotation=90, va="center")
    a.set(xlim=(-80, 1170), ylim=(-80, 400), title="(a) Full-volume partition")
    a.axis("off")
    b.set(
        xlim=(0, 900),
        ylim=(0, 600),
        xlabel="Crossline index",
        ylabel="Inline index",
        title="(b) Top view",
        xticks=[0, 300, 600, 900],
    )
    fig.legend(
        handles=[
            Patch(facecolor=colors[k], label=t)
            for k, t in zip("DVG", ["Training (493)", "Validation (60)", "Guard (48)"])
        ]
        + [Line2D([0], [0], color=colors["L"], label="Labeled (0, 2, 391, 551, 600)")],
        loc="lower center",
        ncol=4,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out / "Figure4.png", dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--counts", type=Path, default=HERE / "evidence")
    p.add_argument("--out", type=Path, default=Path("report"))
    p.add_argument(
        "--volume", type=Path, help="Assembled F3 directory; needed for Figures 3 and 6"
    )
    p.add_argument("--split", type=Path, help="Split manifest from run.py prepare")
    p.add_argument("--tables-only", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    groups = split_groups(a.split)
    tables(a.counts, a.out, groups)
    if not a.tables_only:
        import matplotlib

        matplotlib.use("Agg")
        confusion(a.counts, a.out)
        survey(a.volume, groups, a.out)
        if a.volume:
            sections(a.counts, a.out, a.volume)


if __name__ == "__main__":
    main()
