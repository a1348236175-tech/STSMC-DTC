"""Preflight a class-independent road environment and latent demand mixture."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import networkx as nx
from road_input import CROP, RAW_SHA, choose
import numpy as np
from scipy.special import logsumexp
from shapely import wkt


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = Path(__file__).with_name("protocol.json")
METRES = np.array([111195.0 * np.cos(np.deg2rad(30.61)), 111195.0])


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def wrapped_logpdf(hours, mean, sd):
    hours = np.asarray(hours)
    terms = np.stack([-0.5 * ((hours - mean + 24 * k) / sd) ** 2
                      for k in range(-2, 3)], axis=0)
    return logsumexp(terms, axis=0) - np.log(sd * np.sqrt(2 * np.pi))


def road_graph(source, bounds):
    raw = nx.read_graphml(source)
    if str(raw.graph.get("crs", "")).lower() != "epsg:4326":
        raise ValueError("Expected longitude/latitude road geometry")
    west, south, east, north = bounds
    keep = [n for n, d in raw.nodes(data=True)
            if west <= float(d["x"]) <= east and south <= float(d["y"]) <= north]
    selected = raw.subgraph(keep)
    component = max(nx.strongly_connected_components(selected), key=len)
    # Keep the shortest parallel directed edge and retain its original identity.
    graph = nx.DiGraph()
    for n in sorted(component):
        d = raw.nodes[n]
        graph.add_node(n, x=float(d["x"]), y=float(d["y"]))
    for u, v, key, d in raw.subgraph(component).edges(keys=True, data=True):
        length = float(d["length"])
        if u == v or length <= 0:
            continue
        if graph.has_edge(u, v) and graph[u][v]["length"] <= length:
            continue
        shape = d.get("geometry")
        xy = np.array(wkt.loads(shape).coords if shape else
                      [(graph.nodes[u]["x"], graph.nodes[u]["y"]),
                       (graph.nodes[v]["x"], graph.nodes[v]["y"])], dtype=float)
        start = np.array([graph.nodes[u]["x"], graph.nodes[u]["y"]])
        end = np.array([graph.nodes[v]["x"], graph.nodes[v]["y"]])
        if np.linalg.norm((xy[-1] - start) * METRES) < np.linalg.norm((xy[0] - start) * METRES):
            xy = xy[::-1].copy()
        error = max(np.linalg.norm((xy[0] - start) * METRES),
                    np.linalg.norm((xy[-1] - end) * METRES))
        if error > 5:
            raise ValueError(f"Road geometry not aligned with endpoints: {u}/{v}/{error}")
        graph.add_edge(u, v, length=length, geometry=xy.tolist(),
                       source_key=str(key), osmid=str(d.get("osmid", "")),
                       highway=str(d.get("highway", "unclassified")))
    if not nx.is_strongly_connected(graph):
        raise ValueError("Selected directed routing graph is not strongly connected")
    return graph, dict(source_nodes=raw.number_of_nodes(), source_edges=raw.number_of_edges(),
                      metadata=raw.graph, nodes=graph.number_of_nodes(), edges=graph.number_of_edges())


def environment(graph, cfg, seed):
    rng = np.random.default_rng(seed)
    nodes = list(graph)
    xy = np.array([[graph.nodes[n]["x"], graph.nodes[n]["y"]] for n in nodes])
    lo = np.array(cfg["bbox_lon_lat"][:2])
    hi = np.array(cfg["bbox_lon_lat"][2:])
    shape = np.array(cfg["grid"])
    cells = np.minimum(((xy - lo) / (hi - lo) * shape).astype(int), shape - 1)
    raw_zones = cells[:, 0] + shape[0] * cells[:, 1]
    retained = [int(z) for z in np.unique(raw_zones) if np.sum(raw_zones == z) >= 12]
    pools = [[nodes[i] for i in np.flatnonzero(raw_zones == z)] for z in retained]
    centers = np.array([xy[raw_zones == z].mean(0) for z in retained])
    # The field is sampled once, with no knowledge of demand classes or splits.
    hotspots = rng.choice(len(nodes), size=(6, 3), replace=False)
    d2 = (((centers[:, None, None, :] - xy[hotspots][None, :, :, :]) * METRES) ** 2).sum(-1)
    fields = 0.015 + np.exp(-d2 / (2 * 950.0 ** 2)).sum(-1)
    fields /= fields.sum(1, keepdims=True)
    category_map = np.full((6, 12), 0.01)
    for f in range(6):
        category_map[f, 2 * f:2 * f + 2] = [0.55, 0.35]
    category_map /= category_map.sum(1, keepdims=True)
    poi = fields @ category_map
    sep = np.linalg.norm((centers[:, None, :] - centers[None, :, :]) * METRES, axis=-1)
    a, b = cfg["od_centroid_distance_metres"]
    valid = (sep >= a) & (sep <= b)
    probabilities = []
    for pattern in cfg["patterns"]:
        o = (fields @ np.asarray(pattern["origin"])) ** cfg["functional_preference_power"]
        d = (fields @ np.asarray(pattern["destination"])) ** cfg["functional_preference_power"]
        bias = cfg["demand_background"]
        o = (1 - bias) * o / o.sum() + bias / len(o)
        d = (1 - bias) * d / d.sum() + bias / len(d)
        joint = o[:, None] * d[None, :] * valid
        joint /= joint.sum()
        probabilities.append(joint)
    return dict(nodes=nodes, pools=pools, centers=centers, poi=poi,
                pair_probabilities=np.stack(probabilities), fields=fields)


def posterior(cfg, probabilities, origin, dest, hours):
    logits = np.column_stack([
        np.log(probabilities[c, origin, dest].clip(1e-300)) +
        wrapped_logpdf(hours, p["hour"], p["hour_sd"])
        for c, p in enumerate(cfg["patterns"])])
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def identifiability(cfg, env, seed, count=100000):
    rng = np.random.default_rng(seed)
    p = env["pair_probabilities"]
    labels = rng.integers(len(p), size=count)
    pairs = np.empty(count, dtype=int)
    hours = np.empty(count)
    for c, pat in enumerate(cfg["patterns"]):
        ix = labels == c
        pairs[ix] = rng.choice(p.shape[1] ** 2, size=ix.sum(), p=p[c].ravel())
        hours[ix] = rng.normal(pat["hour"], pat["hour_sd"], size=ix.sum()) % 24
    probs = posterior(cfg, p, pairs // p.shape[1], pairs % p.shape[1], hours)
    return dict(n=count, generator_known_od_time_MAP_accuracy=float((probs.argmax(1) == labels).mean()),
                expected_MAP_accuracy=float(probs.max(1).mean()),
                conditional_entropy_bits=float(-(probs * np.log2(probs.clip(1e-300))).sum(1).mean()),
                chance_accuracy=1 / len(p),
                label="Privileged OD-zone/time diagnostic, NOT a model score or a bound for all observed modalities")


def path_points(graph, route):
    result = []
    edge_ids = []
    for u, v in zip(route[:-1], route[1:]):
        e = graph[u][v]
        points = e["geometry"]
        if result and np.linalg.norm((np.asarray(result[-1]) - points[0]) * METRES) > 5:
            raise ValueError("Disconnected route geometry")
        result.extend(points if not result else points[1:])
        edge_ids.append(f"{u}/{v}/{e['source_key']}")
    xy = np.asarray(result)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0) * METRES, axis=1))]
    good = np.r_[True, np.diff(distance) > 1e-6]
    return xy[good], distance[good], edge_ids


def generate_preflight(cfg, graph, env, out, seed):
    import torch
    import pygeohash
    import csv
    import folium

    rng = np.random.default_rng(seed + 100)
    edges = list(graph.edges)
    data = {}
    fingerprints = set()
    vocab = {"[PAD]": 0, "[MASK]": 1, "[UNK]": 2}
    samples_for_map = []
    all_routes = []
    for split, per_class in cfg["preflight_per_class"].items():
        rows, truth = [], []
        order = np.repeat(np.arange(cfg["K"]), per_class)
        rng.shuffle(order)
        for index, c in enumerate(order):
            pat = cfg["patterns"][int(c)]
            p = env["pair_probabilities"][c]
            pair = int(rng.choice(p.size, p=p.ravel()))
            oz, dz = divmod(pair, len(env["pools"]))
            origin = str(rng.choice(env["pools"][oz]))
            dest = str(rng.choice(env["pools"][dz]))
            costs = rng.lognormal(0.0, 0.18, len(edges))
            for edge, cost in zip(edges, costs):
                attributes = graph.edges[edge]
                arterial = any(tag in attributes["highway"] for tag in ("motorway", "trunk", "primary", "secondary"))
                preference = cfg["road_cost_preferences"][c][0 if arterial else 1]
                attributes["route_cost"] = attributes["length"] * float(cost) * preference
            route = nx.shortest_path(graph, origin, dest, weight="route_cost")
            xy, distance, road_ids = path_points(graph, route)
            if len(xy) < 2 or distance[-1] <= 0:
                raise ValueError("Empty road route")
            points = int(rng.integers(cfg["sequence_points"][0], cfg["sequence_points"][1] + 1))
            sampled_distance = np.linspace(0, distance[-1], points)
            clean = np.column_stack([np.interp(sampled_distance, distance, xy[:, j]) for j in (0, 1)])
            start = float(rng.normal(pat["hour"], pat["hour_sd"]) % 24 * 3600)
            speed = float(np.clip(rng.lognormal(np.log(8.0), 0.2), 4, 15))
            seconds = start + sampled_distance / speed
            obs_cfg = cfg["observation_conditions"]["standard"]
            observed = clean + rng.normal(0, obs_cfg["gps_sigma_m"], clean.shape) / METRES
            seconds += rng.normal(0, obs_cfg["clock_shift_sd_min"] * 60)
            keep = rng.random(points) >= obs_cfg["drop_fraction"]
            keep[[0, -1]] = True
            observed, seconds = observed[keep], seconds[keep]
            if not np.all(np.diff(seconds) > 0):
                raise ValueError("Nonmonotonic timestamps")
            poi = [rng.multinomial(obs_cfg["poi_count"], env["poi"][z]).astype(float) /
                   obs_cfg["poi_count"] for z in (oz, dz)]
            fp = hashlib.sha256(clean.tobytes() + np.float64(start).tobytes()).hexdigest()
            if fp in fingerprints:
                raise ValueError("Duplicate latent trip")
            fingerprints.add(fp)
            tid = hashlib.sha256(f"{seed}/{split}/{index}".encode()).hexdigest()[:24]
            seq = [pygeohash.encode(float(y), float(x), 7) for x, y in observed]
            tokens = [vocab.setdefault(s, len(vocab)) if split == "train" else vocab.get(s, 2) for s in seq]
            rows.append(dict(traj_id=tid, spatial=torch.tensor(tokens, dtype=torch.long),
                             temporal=torch.tensor(np.floor(seconds / 60).astype(int) % 1440),
                             coords=torch.tensor(observed[:, ::-1].copy(), dtype=torch.float32),
                             o_poi=torch.tensor(poi[0], dtype=torch.float32),
                             d_poi=torch.tensor(poi[1], dtype=torch.float32),
                             state_label=0, route_label=0, time_label=0, poi_label=0,
                             is_noise=False, contrast="", state_name=""))
            truth.append(dict(traj_id=tid, state_label=int(c), latent_trip_sha256=fp,
                              origin_zone=oz, dest_zone=dz, start_seconds=start,
                              route_metres=float(distance[-1]), duration_seconds=float(distance[-1] / speed)))
            all_routes.append(dict(traj_id=tid, split=split, road_ids=road_ids))
            if split == "train" and sum(u[0] == c for u in samples_for_map) < 6:
                samples_for_map.append((int(c), xy[:, ::-1].tolist()))
        data[split] = rows
        with (out / f"{split}_truth_only.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(truth[0]))
            writer.writeheader()
            writer.writerows(truth)
    torch.save(data, out / "preflight_inputs_only.pt")
    dump(out / "preflight_vocab.json", vocab)
    dump(out / "latent_road_sequences_audit_only.json", all_routes)
    mp = folium.Map([30.61, 114.28], zoom_start=13, tiles="OpenStreetMap")
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#6A3D9A", "#555555"]
    for c in range(cfg["K"]):
        group = folium.FeatureGroup(name=f"M{c}: {cfg['patterns'][c]['name']}", show=c == 0)
        for lab, geometry in samples_for_map:
            if lab == c:
                folium.PolyLine(geometry, color=colors[c], opacity=0.65, weight=3).add_to(group)
        group.add_to(mp)
    folium.LayerControl(collapsed=False).add_to(mp)
    mp.save(str(out / "preflight_routes.html"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    center = np.array([114.28, 30.61])
    lines = [(np.asarray(e["geometry"]) - center) * METRES / 1000
             for _, _, e in graph.edges(data=True)]
    fig, axes = plt.subplots(2, 4, figsize=(16, 9), constrained_layout=True)
    for c, ax in enumerate(axes.flat):
        ax.add_collection(LineCollection(lines, colors="#c6c6c6", linewidths=0.25, alpha=0.65))
        for lab, geometry in samples_for_map:
            if lab == c:
                pts = (np.asarray(geometry)[:, ::-1] - center) * METRES / 1000
                ax.plot(pts[:, 0], pts[:, 1], color=colors[c], linewidth=1.1, alpha=.7)
        ax.autoscale()
        ax.set_aspect("equal")
        ax.set_title(f"M{c}: six sampled trips", fontsize=11)
        ax.set_xlabel("East (km)")
        ax.set_ylabel("North (km)")
    fig.suptitle("RoadMix v1.2: generated road paths\nSimulated demand | Roads © OpenStreetMap contributors", fontsize=14)
    fig.savefig(out / "preflight_routes_300dpi.png", dpi=300)
    plt.close(fig)
    return dict(samples={s: len(rows) for s, rows in data.items()}, unique_latent_trips=len(fingerprints),
                vocab_size=len(vocab), path_check="all directed edges connected; geometry endpoint error <=5m",
                primary_model_features="observed coordinates/tokens, minute of day, observed 12-D endpoint counts",
                warning="Generator diagnostics only; this sample is not a training or evaluation cohort.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026112001)
    args = parser.parse_args()
    cfg = json.loads(PROTOCOL.read_text("utf-8"))
    out = args.out.resolve()
    source, sha = choose()
    if source == CROP:
        graph = nx.node_link_graph(json.loads(source.read_bytes()), edges="edges")
        info = dict(nodes=graph.number_of_nodes(), edges=graph.number_of_edges())
        if info != dict(nodes=3903, edges=8581) or not nx.is_strongly_connected(graph):
            raise ValueError("Unexpected routing graph")
    else:
        graph, info = road_graph(source, cfg["bbox_lon_lat"])
    out.mkdir(parents=True, exist_ok=False)
    env = environment(graph, cfg, args.seed)
    obs = identifiability(cfg, env, args.seed + 1)
    print(json.dumps(dict(graph=info, oracle=obs), indent=2), flush=True)
    dump(out / "protocol_snapshot.json", cfg)
    if obs["expected_MAP_accuracy"] < cfg["data_acceptance"]["minimum_generator_known_MAP"]:
        dump(out / "audit.json", dict(status="rejected_before_training", graph=info, identifiability=obs))
        raise ValueError("Latent mechanisms overlap too much for the fixed acceptance criterion")
    dump(out / "environment.json", dict(zones=env["centers"].tolist(),
                                        poi_distributions=env["poi"].tolist(),
                                        functional_fields=env["fields"].tolist(),
                                        pair_probabilities=env["pair_probabilities"].tolist()))
    audit = generate_preflight(cfg, graph, env, out, args.seed)
    if source == CROP:
        (out / "road_network.json").write_bytes(source.read_bytes())
        if digest(out / "road_network.json") != sha:
            raise ValueError("Subgraph changed during preflight")
    else:
        dump(out / "road_network.json", nx.node_link_data(graph, edges="edges"))
    result = dict(status="simulation_generator_preflight_completed",
                  environment_seed=args.seed, graph=info, identifiability=obs, cohort=audit,
                  sources={"protocol_sha256": digest(PROTOCOL), "generator_sha256": digest(__file__),
                           "road_input": source.name, "original_graphml_sha256": RAW_SHA,
                           "road_graph_sha256": sha},
                  files={p.name: digest(p) for p in out.iterdir() if p.is_file()})
    dump(out / "audit.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
