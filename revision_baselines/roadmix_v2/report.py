"""Raw geographic figures and a readable, evidence-linked dataset report."""
from pathlib import Path
import os
import json
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import folium

from core import load, ROOT


def figures(home, env):
    examples = load(home / "examples_audit_only.json")
    info = load(home / "dataset_info.json")
    roads = [data["geometry"] for _, _, data in env.graph.edges(data=True)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    colors = ["#2171b5", "#d95f02"]
    for corridor, ax in enumerate(axes.ravel()):
        selected = [row for row in examples if row["corridor"] == corridor]
        ax.add_collection(LineCollection(roads, colors="#c7cbce", linewidths=.35, alpha=.65, zorder=0))
        xy_all = []
        for row in selected:
            xy = np.asarray(row["full_road_lonlat"])
            xy_all.append(xy)
            ax.plot(xy[:, 0], xy[:, 1], color=colors[row["route"]],
                    linestyle="--" if row["context"] else "-", linewidth=1.0, alpha=.62)
        xy = np.concatenate(xy_all)
        extent = xy.max(0)-xy.min(0)
        metres = np.array([111195.*np.cos(np.deg2rad(30.61)), 111195.])
        centre = (xy.max(0)+xy.min(0))/2
        radius = max(extent*metres)*.535
        lower, upper = centre-radius/metres, centre+radius/metres
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), xlabel="Longitude", ylabel="Latitude",
               title=f"OD corridor {corridor}; three matched groups")
        ax.set_aspect(1/np.cos(np.deg2rad(30.61)))
        ax.ticklabel_format(style="plain", useOffset=False)
        ax.grid(alpha=.12)
    handles = [Line2D([0], [0], color=color, label=f"Route {i}", linewidth=2) for i, color in enumerate(colors)]
    if info["scenario"] == "J8":
        handles += [Line2D([0], [0], color="#555555", linestyle=style, label=name)
                    for style, name in (("-", "Employment-enriched destination"), ("--", "Service-enriched destination"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(f"{info['scenario']} raw road paths | Environment {env.seed}\n"
                 "Road geometry © OpenStreetMap contributors", fontsize=13)
    fig.savefig(home / "raw_road_paths_300dpi.png", dpi=300)
    plt.close(fig)
    centre = env.xy.mean(0)
    map_ = folium.Map(location=[centre[1], centre[0]], zoom_start=12, tiles="OpenStreetMap")
    for corridor in range(4):
        for route in range(2):
            layer = folium.FeatureGroup(name=f"OD{corridor} / route{route}", show=corridor == 0)
            for row in examples:
                if row["corridor"] != corridor or row["route"] != route:
                    continue
                xy = np.asarray(row["full_road_lonlat"])
                folium.PolyLine(xy[:, ::-1].tolist(), color=colors[route], weight=3, opacity=.65,
                               dash_array="6,4" if row["context"] else None,
                               tooltip=f"{row['traj_id']} | context {row['context']} | full road path").add_to(layer)
                folium.CircleMarker(xy[0, ::-1].tolist(), radius=3, color="#111111", fill=True).add_to(layer)
                folium.CircleMarker(xy[-1, ::-1].tolist(), radius=3, color=colors[route], fill=True).add_to(layer)
            layer.add_to(map_)
    folium.LayerControl(collapsed=False).add_to(map_)
    map_.save(str(home / "raw_road_paths_map.html"))
    with (home / "train_truth_only.csv").open(encoding="utf-8-sig", newline="") as stream:
        truth = list(csv.DictReader(stream))
    counts = np.zeros((8, 24))
    for row in truth:
        counts[int(row["state_label"]), int(float(row["departure_hour"])) % 24] += 1
    counts /= counts.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    image = ax.imshow(counts, aspect="auto", cmap="YlGnBu", vmin=0)
    ax.set(xlabel="Latent departure hour (audit only)", ylabel="Generated state", xticks=np.arange(24), yticks=np.arange(8),
           title=f"{info['scenario']}: train departure distribution")
    fig.colorbar(image, ax=ax, label="Within-state proportion")
    fig.savefig(home / "departure_distribution_300dpi.png", dpi=300)
    plt.close(fig)


def build_report():
    from generate import OUT, RUN
    plan = load(RUN / "plan.json")
    rows = []
    for tier in ("pilot", "formal"):
        for env in plan["protocol"]["environment_seeds"]:
            for scene in ("P8", "J8"):
                home = OUT / tier / f"env_{env}" / scene
                if not (home / "verified.json").exists():
                    continue
                result = load(home / "verified.json")
                stats = result["statistics"]
                if not result.get("passed"):
                    continue
                relative = Path(os.path.relpath(home, RUN)).as_posix()
                rows.append(f"<tr><td>{tier}</td><td>{env}</td><td>{scene}</td>"
                            f"<td>{stats['train']['n']}/{stats['val']['n']}/{stats['test']['n']}</td>"
                            f"<td>{stats['val']['oov_ratio']:.3%}</td>"
                            f"<td><a href='{relative}/verified.json'>Checks</a> | "
                            f"<a href='{relative}/raw_road_paths_300dpi.png'>Paths</a></td></tr>")
    document = """<!doctype html><html lang="en"><meta charset="utf-8">
    <title>Simulation data checks</title><h1>Simulation data checks</h1>
    <p>Rows describe verified datasets, not clustering results. The J32 analysis uses
    formal J8 data from environment 2026112502. Each of four corridors contains
    eight route, time and destination combinations. J32 labels are 8 * corridor +
    state_label. P8 and pilot cohorts are auxiliary generator outputs.</p>
    <p>Roads © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>.</p>
    <table><tr><th>Stage</th><th>Environment</th><th>Generator</th>
    <th>Train/validation/test</th><th>Validation OOV</th><th>Files</th></tr>"""
    document += "".join(rows) + "</table></html>"
    (RUN / "DATA_DESIGN_AND_AUDIT.html").write_text(document, encoding="utf-8")


if __name__ == "__main__":
    build_report()
