"""RoadMix v2 geometry and explicitly paired, observed data construction."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent
sys.path.insert(0, str(BASE / "roadmix_v1"))
from prepare import METRES, path_points, digest
from road_input import choose


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def split_for(origin, destination):
    bucket = int(hashlib.sha256(f"RoadMix-v2/OD/{origin}/{destination}".encode()).hexdigest()[:16], 16) % 7
    return "train" if bucket < 4 else ("val" if bucket == 4 else "test")


def state(scenario, corridor, route, time, context):
    return 2 * corridor + route if scenario == "P8" else 4 * route + 2 * time + context


def field(xy, seed, cfg):
    spec = cfg["shared_poi_field"]
    rng = np.random.default_rng(seed)
    hotspots = rng.choice(len(xy), size=(6, spec["hotspots_per_group"]), replace=False)
    d2 = (((xy[:, None, None] - xy[hotspots][None]) * METRES) ** 2).sum(-1)
    functions = spec["floor"] + np.exp(-d2 / (2 * spec["bandwidth_m"] ** 2)).sum(-1)
    functions /= functions.sum(1, keepdims=True)
    mapping = np.full((6, 12), spec["category_background"])
    for i in range(6):
        mapping[i, 2*i:2*i+2] = spec["main_category_weights"]
    mapping /= mapping.sum(1, keepdims=True)
    return functions, functions @ mapping, hotspots


class RoadEnvironment:
    def __init__(self, cfg, seed):
        self.cfg, self.seed = cfg, seed
        source = ROOT / cfg["source_graph"]
        audit = load(ROOT / cfg["source_graph_audit"])
        assert digest(source) == audit["files"][source.name]
        if choose()[1] != audit["sources"]["road_graph_sha256"]:
            raise ValueError("Road input differs from preflight")
        self.graph = nx.node_link_graph(load(source), edges="edges")
        self.nodes = list(self.graph)
        self.index = {node: i for i, node in enumerate(self.nodes)}
        self.xy = np.array([[self.graph.nodes[n]["x"], self.graph.nodes[n]["y"]] for n in self.nodes])
        self.tree = cKDTree(self.xy * METRES)
        self.functions, self.poi, self.hotspots = field(self.xy, seed, cfg)
        edges = sorted(self.graph.edges, key=lambda e: (self.index[e[0]], self.index[e[1]]))
        self.edge_index = {edge: i for i, edge in enumerate(edges)}
        row = np.array([self.index[u] for u, _ in edges])
        self.col = np.array([self.index[v] for _, v in edges], dtype=np.int32)
        self.ptr = np.r_[0, np.cumsum(np.bincount(row, minlength=len(self.nodes)))].astype(np.int32)
        self.length = np.array([self.graph.edges[e]["length"] for e in edges])
        self.base_graph = self.matrix(self.length)

    def matrix(self, cost):
        return csr_matrix((cost, self.col, self.ptr), shape=(len(self.nodes), len(self.nodes)))

    def segment(self, matrix, origin, destination):
        _, predecessors = dijkstra(matrix, directed=True, indices=int(origin), return_predecessors=True)
        current, path = int(destination), [int(destination)]
        while current != origin:
            current = int(predecessors[current])
            if current < 0 or len(path) > len(self.nodes):
                raise ValueError("No connected directed path")
            path.append(current)
        return path[::-1]

    def route(self, matrix, origin, destination, via):
        indices = self.segment(matrix, origin, via) + self.segment(matrix, via, destination)[1:]
        if len(set(indices)) != len(indices):
            raise ValueError("Gateway causes a loop")
        nodes = [self.nodes[i] for i in indices]
        xy, progress, road_ids = path_points(self.graph, nodes)
        edge_set = {self.edge_index[e] for e in zip(nodes[:-1], nodes[1:])}
        return dict(xy=xy, progress=progress, road_ids=road_ids, nodes=nodes,
                    length=float(progress[-1]), edges=edge_set)

    def pair(self, matrix, origin, destination, gateways, gateway_pools):
        routes = [self.route(matrix, origin, destination, v) for v in gateways]
        for route, path in enumerate(routes):
            forbidden = {self.nodes[i] for i in gateway_pools[1-route]}
            if forbidden.intersection(path["nodes"]):
                raise ValueError("Path enters the opposite route-family gateway")
        a, b = routes
        shared, union = a["edges"] & b["edges"], a["edges"] | b["edges"]
        overlap = float(self.length[list(shared)].sum() / self.length[list(union)].sum())
        low, high = self.cfg["edge_jaccard_range"]
        shortest = float(dijkstra(self.base_graph, directed=True, indices=origin)[destination])
        lengths = [r["length"] for r in routes]
        limits = self.cfg["path_length_m"]
        if not low <= overlap <= high:
            raise ValueError("Road overlap outside declared range")
        if max(lengths) / min(lengths) > self.cfg["max_pair_length_ratio"]:
            raise ValueError("Unequal route lengths")
        if any(not limits[0] <= n <= limits[1] or n > self.cfg["max_path_detour"] * shortest for n in lengths):
            raise ValueError("Path length/detour outside declared bounds")
        for r in routes:
            r["overlap"] = overlap
            r["detour"] = r["length"] / shortest
        return routes

    def corridors(self):
        cfg = self.cfg
        score = self.functions[:, 1] - self.functions[:, 2]
        semantic = cfg["destination_context"]
        eligible = self.functions[:, 1:3].sum(1) >= semantic["combined_share_min"]
        masks = [eligible & (score >= semantic["functional_share_difference_min"]),
                 eligible & (score <= -semantic["functional_share_difference_min"])]
        candidate_pools = self.tree.query_ball_point(self.xy * METRES, cfg["destination_radius_m"])
        mixed = [i for i, pool in enumerate(candidate_pools)
                 if min(np.sum(mask[pool]) for mask in masks) >= cfg["min_pool_nodes"]]
        if not mixed:
            raise ValueError("No mixed-function destination neighborhood")
        rng = np.random.default_rng([self.seed, 910])
        accepted, rejected = [], {}
        for trial in range(cfg["max_corridor_candidates"]):
            d = int(rng.choice(mixed))
            distances = np.linalg.norm((self.xy - self.xy[d]) * METRES, axis=1)
            origins = np.flatnonzero((distances >= cfg["od_distance_m"][0]) &
                                    (distances <= cfg["od_distance_m"][1]))
            if not len(origins):
                continue
            o = int(rng.choice(origins))
            if any(np.linalg.norm((self.xy[o] - self.xy[c["origin_anchor"]]) * METRES) +
                   np.linalg.norm((self.xy[d] - self.xy[c["destination_anchor"]]) * METRES) < 1400 for c in accepted):
                continue
            op = self.tree.query_ball_point(self.xy[o] * METRES, cfg["origin_radius_m"])
            dp = [sorted(i for i in candidate_pools[d] if mask[i]) for mask in masks]
            vector = (self.xy[d] - self.xy[o]) * METRES
            normal = np.array([-vector[1], vector[0]]) / np.linalg.norm(vector)
            middle = (self.xy[d] + self.xy[o]) / 2 * METRES
            gateways = [sorted(self.tree.query_ball_point(middle + sign * cfg["gateway_offset_m"] * normal,
                                                         cfg["gateway_radius_m"])) for sign in (-1, 1)]
            if min(map(len, [op, *dp, *gateways])) < cfg["min_pool_nodes"]:
                continue
            representatives = [min(pool, key=lambda i: np.linalg.norm(self.xy[i] - self.xy[d])) for pool in dp]
            via = [min(pool, key=lambda i: np.linalg.norm(self.xy[i] * METRES -
                   (middle + sign * cfg["gateway_offset_m"] * normal))) for pool, sign in zip(gateways, (-1, 1))]
            try:
                for target in representatives:
                    self.pair(self.base_graph, o, target, via, gateways)
            except ValueError as error:
                rejected[str(error)] = rejected.get(str(error), 0) + 1
                continue
            accepted.append(dict(id=len(accepted), origin_anchor=o, destination_anchor=d,
                                 origin_pool=sorted(op), destination_pools=dp, gateway_pools=gateways))
            if len(accepted) == cfg["corridors"]:
                return dict(corridors=accepted, candidates_examined=trial+1, rejection_counts=rejected,
                            selection_uses_model_scores=False)
        raise ValueError(f"Only {len(accepted)} of four feasible corridors after fixed budget: {rejected}")

    def group(self, corridor, scenario, split, rng):
        reasons = {}
        # Sample the original endpoint law conditional on the frozen OD split.
        # This avoids repeatedly drawing endpoint pairs belonging to another split.
        key = (corridor["id"], scenario, split)
        if not hasattr(self, "endpoint_cache"):
            self.endpoint_cache = {}
        if key not in self.endpoint_cache:
            original = corridor["destination_pools"] if scenario == "J8" else [sum(corridor["destination_pools"], [])]
            choices, weights = [], []
            for o in corridor["origin_pool"]:
                pools = [[d for d in pool if split_for(self.nodes[o], self.nodes[d]) == split] for pool in original]
                weight = int(np.prod([len(pool) for pool in pools]))
                if weight:
                    choices.append((o, pools))
                    weights.append(weight)
            if not choices:
                raise ValueError("No endpoints for the predeclared split")
            self.endpoint_cache[key] = choices, np.asarray(weights) / np.sum(weights)
        choices, probabilities = self.endpoint_cache[key]
        for attempt in range(self.cfg["max_group_attempts"]):
            o, pools = choices[int(rng.choice(len(choices), p=probabilities))]
            destinations = [int(rng.choice(pool)) for pool in pools]
            via = [int(rng.choice(pool)) for pool in corridor["gateway_pools"]]
            matrix = self.matrix(self.length * rng.lognormal(0, self.cfg["edge_cost_log_sd"], len(self.length)))
            try:
                paths = [self.pair(matrix, o, d, via, corridor["gateway_pools"]) for d in destinations]
            except ValueError as error:
                reasons[str(error)] = reasons.get(str(error), 0) + 1
                continue
            lengths = [p["length"] for pair in paths for p in pair]
            min_speed, max_speed = self.cfg["speed_mps"]
            minimum, maximum = max(lengths) / max_speed, min(lengths) / min_speed
            if minimum > maximum:
                reasons["shared_duration"] = reasons.get("shared_duration", 0) + 1
                continue
            duration = float(np.clip(np.mean(lengths) / rng.lognormal(np.log(8), .15), minimum, maximum))
            points = int(rng.integers(self.cfg["sequence_points"][0], self.cfg["sequence_points"][1]+1))
            clocks = [float(rng.uniform(0, 24))] if scenario == "P8" else [
                float(rng.normal(h, self.cfg["departure_J8"]["sd_hour"]) % 24)
                for h in self.cfg["departure_J8"]["centres_hour"]]
            return dict(origin=o, destinations=destinations, paths=paths, duration=duration,
                        points=points, clocks=clocks, rejected=reasons, attempts=attempt+1)
        raise RuntimeError(f"Group sampling exhausted; {scenario}/{split}/{corridor['id']}: {reasons}")


def observe_group(env, group, condition, rng):
    spec = env.cfg["observations"][condition]
    n = group["points"]
    keep = rng.random(n) >= spec["drop_fraction"]
    keep[[0, -1]] = True
    noise = rng.normal(0, spec["gps_sigma_m"], (n, 2)) / METRES
    shift = rng.normal(0, spec["clock_shift_sd_min"] * 60)
    source = rng.multinomial(spec["poi_count"], env.poi[group["origin"]]).astype(np.float32) / spec["poi_count"]
    dest = [rng.multinomial(spec["poi_count"], env.poi[d]).astype(np.float32) / spec["poi_count"]
            for d in group["destinations"]]
    result = []
    for context, pair in enumerate(group["paths"]):
        for route, path in enumerate(pair):
            pos = np.linspace(0, path["length"], n)
            clean = np.column_stack([np.interp(pos, path["progress"], path["xy"][:, j]) for j in (0, 1)])
            observed = (clean + noise)[keep]
            for period, clock in enumerate(group["clocks"]):
                seconds = clock * 3600 + np.linspace(0, group["duration"], n) + shift
                result.append(dict(context=context, route=route, period=period,
                                   coords=observed.copy(), seconds=seconds[keep],
                                   origin_poi=source.copy(), destination_poi=dest[context].copy(),
                                   path=path, clean=clean[keep]))
    return result
