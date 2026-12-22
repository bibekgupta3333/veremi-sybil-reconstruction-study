"""Render the paper figure and the descriptive window-size plot from aggregate means."""

import csv
import json
import statistics
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SOURCE = Path(__file__).with_name("plot_input.json")
TIMESNET = Path(__file__).resolve().parents[2] / "analysis/evaluation/clean_t32_auroc.csv"
OUT_DIR = Path(__file__).resolve().parent
COLUMN_WIDTH_IN = 3.3
FONT_PT = 9


class FigureMaker:
    """Builds the paper figures from the values file."""

    def __init__(self, source: Path, out_dir: Path, timesnet: Path) -> None:
        self._values = json.loads(source.read_text())
        with timesnet.open(newline="") as handle:
            self._timesnet = [
                float(row["auroc"]) for row in csv.DictReader(handle)
                if (row["attack"], row["score"], row["encoder"]) == ("gridsybil", "knn_k5", "trained")
            ]
        if len(self._timesnet) != 3:
            raise ValueError("Expected three clean TimesNet runs.")
        self._out_dir = out_dir
        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times"],
                "font.size": FONT_PT,
                "axes.labelsize": FONT_PT,
                "xtick.labelsize": FONT_PT,
                "ytick.labelsize": FONT_PT,
                "legend.fontsize": FONT_PT,
                "axes.linewidth": 0.6,
                "axes.unicode_minus": False,
                "mathtext.fontset": "stix",
                "pdf.use14corefonts": True,
            }
        )

    def auroc_vs_window(self) -> Path:
        """GridSybil test window AUROC (mean +- sd over seeds 0-3) against window length T."""
        table = self._values["main_table_gridsybil"]
        columns = table["columns"]
        rows = {row["key"]: row for row in table["rows"]}
        series = (
            ("supervised_convae_head", "Supervised, head", "k", "-", "s"),
            ("oneclass_convae_recon", "One-class, recon.", "#1f4e9c", "-", "o"),
            ("mae_tabresnet_masked_recon", "Masked AE TabResnet", "#2a8a4a", "-.", "^"),
            ("unlabelled_convae_recon", "Unlabeled, recon.", "#c0392b", "--", "v"),
            ("oneclass_convae_maha", "One-class, Mahal.", "#7f7f7f", ":", "D"),
        )
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.6))
        x = list(range(len(columns)))
        for key, label, colour, style, marker in series:
            cells = [rows[key]["cells"][t] for t in columns]
            pts = [(i, c["mean"], c["sd"]) for i, c in zip(x, cells) if c["mean"] is not None]
            ax.errorbar(
                [p[0] for p in pts],
                [p[1] for p in pts],
                yerr=[p[2] for p in pts],
                label=label,
                color=colour,
                linestyle=style,
                marker=marker,
                markersize=3.2,
                linewidth=1.0,
                capsize=1.5,
                elinewidth=0.6,
            )
        ax.errorbar([columns.index("T32")], [statistics.mean(self._timesnet)],
                yerr=[statistics.stdev(self._timesnet)], capsize=1.5, color="k", linestyle="none", marker="*", markersize=7,
                markerfacecolor="white", markeredgecolor="k", markeredgewidth=0.8, label="TimesNet kNN-5 (3 seeds)")
        length_only = table["length_only"]["one_class_and_masked_ae_test"]
        ax.plot(x, [length_only[t] for t in columns], color="k", linestyle=(0, (1, 1)), linewidth=0.9,
                marker="x", markersize=3, label="Length only")
        ax.axhline(0.5, color="0.45", linewidth=0.7, linestyle=(0, (6, 2)), label="Chance (0.5)")
        ax.axvline(1.5, color="0.6", linewidth=0.6, linestyle="--")
        ax.text(0.75, 1.01, "GridSybil only", ha="center", va="bottom", color="0.25", transform=ax.get_xaxis_transform())
        ax.text(3.5, 1.01, "all eight scenarios", ha="center", va="bottom", color="0.25", transform=ax.get_xaxis_transform())
        ax.set_xticks(x, [t[1:] for t in columns])
        ax.set_xlabel("Window length T (messages)")
        ax.set_ylabel("Window AUROC")
        ax.set_ylim(0.3, 1.0)
        handles, labels = ax.get_legend_handles_labels()
        order = [labels.index(name) for name in [s[1] for s in series] + ["TimesNet kNN-5 (3 seeds)", "Length only", "Chance (0.5)"]]
        ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, loc="upper center", ncol=2, handlelength=2.2, columnspacing=0.6,
                  handletextpad=0.4, labelspacing=0.25, bbox_to_anchor=(0.45, -0.30))
        ax.grid(axis="y", linewidth=0.3, color="0.85")
        return self._save(fig, "auroc_vs_window.pdf")

    def length_confound(self, window: str = "T32") -> Path:
        """Length only vs TabResnet masked reconstruction (raw and length-matched) for all four attacks."""
        grid = self._values["main_table_gridsybil"]
        grid_raw = {row["key"]: row for row in grid["rows"]}["mae_tabresnet_masked_recon"]["cells"][window]["mean"]
        grid_lm = grid["length_matched_gridsybil"]["mae_tabresnet_masked_recon_length_matched"][window]["mean"]
        grid_len = grid["length_only"]["one_class_and_masked_ae_test"][window]
        other = self._values["other_attacks_all_folder"]
        attacks = ["GridSybil"] + list(other["attacks"])
        rows = {row["key"]: row for row in other["rows"]}
        others = other["attacks"]
        series = (
            ("Length only", [grid_len] + [other["length_only"][a][window] for a in others], "s", "0.15", "0.35"),
            ("TabResnet, raw",
             [grid_raw] + [rows["mae_tabresnet_masked_recon"]["cells"][a][window]["mean"] for a in others],
             "o", "#0072B2", "#56B4E9"),
            ("TabResnet, length-matched",
             [grid_lm] + [rows["mae_tabresnet_masked_recon_length_matched"]["cells"][a][window]["mean"] for a in others],
             "^", "#B5470A", "#E69F00"),
        )
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 1.5))
        ys = list(range(len(attacks)))[::-1]
        for y in ys:
            ax.axhline(y, color="0.88", linewidth=0.4, zorder=0)
        for k, (label, values, marker, edge, face) in enumerate(series):
            ax.plot(values, [y + (1 - k) * 0.18 for y in ys], linestyle="none", marker=marker, markersize=5,
                    markeredgecolor=edge, markerfacecolor=face, markeredgewidth=0.9, label=label)
        ax.axvline(0.5, color="0.45", linewidth=0.7, linestyle=(0, (6, 2)))
        ax.text(0.505, -0.62, "chance", ha="left", va="bottom", color="0.25")
        ax.set_yticks(ys, attacks)
        ax.set_ylim(-0.7, len(attacks) - 0.4)
        ax.set_xlim(0.45, 1.025)
        ax.set_xlabel(f"Window AUROC at T = {window[1:]}")
        ax.legend(frameon=False, loc="lower left", ncol=2, handletextpad=0.3, columnspacing=0.8,
                  labelspacing=0.25, bbox_to_anchor=(-0.38, 1.0))
        return self._save(fig, "length_confound.pdf")

    def _save(self, fig: plt.Figure, name: str) -> Path:
        path = self._out_dir / name
        fig.tight_layout(pad=0.2)
        fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
        plt.close(fig)
        self._embed_fonts(path)
        return path

    @staticmethod
    def _embed_fonts(path: Path) -> None:
        """Rewrites the PDF with Ghostscript so the core font is embedded (subset Type 1C); no-op without gs."""
        gs = shutil.which("gs")
        if gs is None:
            print(f"warning: Ghostscript not found, {path.name} keeps an unembedded core font")
            return
        tmp = path.with_suffix(".gs.pdf")
        subprocess.run(
            [gs, "-q", "-o", str(tmp), "-sDEVICE=pdfwrite", "-dPDFSETTINGS=/prepress", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
             "-dCompatibilityLevel=1.5", str(path)],
            check=True,
        )
        tmp.replace(path)


if __name__ == "__main__":
    maker = FigureMaker(SOURCE, OUT_DIR, TIMESNET)
    print(maker.auroc_vs_window())
    print(maker.length_confound())
