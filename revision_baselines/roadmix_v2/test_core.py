import unittest
import numpy as np

from core import RoadEnvironment, load, state, split_for, field, observe_group
from pathlib import Path


class RoadMixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load(Path(__file__).with_name("protocol.json"))
        cls.env = RoadEnvironment(cls.cfg, cls.cfg["environment_seeds"][0])
        cls.selection = cls.env.corridors()
        cls.group = cls.env.group(cls.selection["corridors"][0], "J8", "train", np.random.default_rng(42))

    def test_factorial_labels(self):
        self.assertEqual({state("J8", 0, r, t, c) for r in range(2) for t in range(2) for c in range(2)}, set(range(8)))
        self.assertEqual({state("P8", c, r, 0, 0) for c in range(4) for r in range(2)}, set(range(8)))

    def test_split_stable(self):
        for o in self.env.nodes[:5]:
            for d in self.env.nodes[5:15]:
                self.assertEqual(split_for(o, d), split_for(o, d))
                self.assertIn(split_for(o, d), ("train", "val", "test"))

    def test_field_no_class_argument(self):
        functions, poi, hotspots = field(self.env.xy, self.env.seed, self.cfg)
        np.testing.assert_array_equal(poi, self.env.poi)
        np.testing.assert_allclose(poi.sum(1), 1)
        self.assertTrue((poi > 0).all())

    def test_geometry_and_speed(self):
        pools = self.selection["corridors"][0]["gateway_pools"]
        for pair in self.group["paths"]:
            for route, path in enumerate(pair):
                self.assertEqual(len(path["nodes"]), len(set(path["nodes"])))
                self.assertTrue(all(self.env.graph.has_edge(a, b) for a, b in zip(path["nodes"][:-1], path["nodes"][1:])))
                self.assertGreaterEqual(path["length"]/self.group["duration"], 4-1e-8)
                self.assertLessEqual(path["length"]/self.group["duration"], 14+1e-8)
                self.assertLessEqual(path["detour"], 1.8)
                self.assertTrue({self.env.nodes[i] for i in pools[route]}.intersection(path["nodes"]))
                self.assertFalse({self.env.nodes[i] for i in pools[1-route]}.intersection(path["nodes"]))

    def test_observed_matching(self):
        for condition in ("standard", "clean", "stress"):
            records = observe_group(self.env, self.group, condition, np.random.default_rng(51))
            rows = {(x["route"], x["period"], x["context"]): x for x in records}
            self.assertEqual(len(rows), 8)
            for (r, t, c), row in rows.items():
                np.testing.assert_array_equal(row["seconds"], rows[1-r, t, 1-c]["seconds"])
                np.testing.assert_array_equal(row["coords"], rows[r, 1-t, c]["coords"])
                np.testing.assert_array_equal(row["coords"][[0, -1]], rows[1-r, t, c]["coords"][[0, -1]])
                np.testing.assert_array_equal(row["origin_poi"], rows[1-r, 1-t, 1-c]["origin_poi"])
                np.testing.assert_array_equal(row["destination_poi"], rows[1-r, 1-t, c]["destination_poi"])
                self.assertTrue((np.diff(row["seconds"]) > 0).all())

    def test_endpoint_context_is_observable_field(self):
        a, b = self.group["destinations"]
        self.assertGreaterEqual(self.env.functions[a, 1]-self.env.functions[a, 2], .06)
        self.assertGreaterEqual(self.env.functions[b, 2]-self.env.functions[b, 1], .06)
        self.assertNotEqual(a, b)

    def test_all_corridor_split_combinations(self):
        for seed in self.cfg["environment_seeds"]:
            env = self.env if seed == self.env.seed else RoadEnvironment(self.cfg, seed)
            for corridor in env.corridors()["corridors"]:
                for scene in ("P8", "J8"):
                    for i, split in enumerate(("train", "val", "test")):
                        group = env.group(corridor, scene, split, np.random.default_rng([seed, corridor["id"], i, ord(scene[0])]))
                        self.assertTrue(all(split_for(env.nodes[group["origin"]], env.nodes[d]) == split for d in group["destinations"]))


if __name__ == "__main__":
    unittest.main()
