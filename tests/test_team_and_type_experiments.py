"""The scripts behind docs/FIRE_TYPES.md and the flights with a different network in each aircraft."""
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

types = import_module("experiments.fire-types.analyse")


def row(**values):
    return {"none": 100.0, "start": 0.0, "fair": 50.0, **values}


class FireTypes(unittest.TestCase):
    def test_the_class_is_the_share_of_growth_that_the_fair_rule_avoids(self):
        self.assertEqual(types.difficulty(row(none=2.0, fair=0.0)), "no growth")
        self.assertEqual([types.difficulty(row(fair=ha)) for ha in (0.0, 25.0, 26.0, 75.0, 76.0, 120.0)],
                         ["easy", "easy", "medium", "medium", "difficult", "difficult"])
        self.assertEqual(types.difficulty(row(start=60.0, fair=71.0)), "medium")  # 29 of the 40 ha it would grow

    def test_groups_are_found_whatever_the_seed_and_compared_without_their_names(self):
        rng = np.random.default_rng(1)
        points = np.vstack([rng.normal(centre, 0.1, (20, 2)) for centre in ((0, 0), (5, 0), (0, 5))])
        first, second = (types.kmeans(points, 3, seed) for seed in (0, 9))
        self.assertEqual(sorted(np.bincount(first)), [20, 20, 20])
        self.assertEqual(types.rand_index(first, second), 1.0)
        self.assertAlmostEqual(types.rand_index(first, (first + 1) % 3), 1.0)
        self.assertLess(abs(types.rand_index(first, rng.integers(0, 3, 60))), 0.15)

    def test_only_dry_shrub_is_split_and_its_parts_are_ordered_by_growth(self):
        rng = np.random.default_rng(2)
        rows = [{**{name: float(rng.normal()) for name in types.CLUSTERED}, "cluster": "C1", "growth": 1.0, "incident": "A"}]
        for part, growth in enumerate((300.0, 20.0)):
            rows += [{**{name: float(10 * part + rng.normal()) + 20 for name in types.CLUSTERED}, "cluster": "C5", "growth": growth, "incident": f"F{i % 10}"}
                     for i in range(30)]
        with redirect_stdout(io.StringIO()):
            types.subdivide(rows)
        self.assertEqual(rows[0]["cluster"], "C1")
        self.assertTrue(all(r["cluster"].startswith("C5") for r in rows[1:]))
        smallest = min(r["cluster"] for r in rows[1:])
        self.assertEqual({r["growth"] for r in rows if r["cluster"] == smallest}, {20.0})

    def test_order_statistics(self):
        self.assertEqual(types.auc(np.array([1.0, 2.0, 3.0, 4.0]), np.array([False, False, True, True])), 1.0)
        self.assertEqual(types.auc(np.array([1.0, 1.0]), np.array([False, True])), 0.5)
        x = np.array([1.0, 2.0, 2.0, 9.0])
        self.assertAlmostEqual(types.spearman(x, x ** 3), 1.0)
        self.assertAlmostEqual(types.spearman(x, -x), -1.0)
        self.assertEqual(types.spearman(x, np.zeros(4)), 0.0)

    def test_no_interval_with_few_areas(self):
        self.assertEqual(types.interval(np.ones(4), list("abcd")), "(few fires)")
        self.assertEqual(types.interval(np.ones(5), list("abcde")), "[+1.00, +1.00]")


@unittest.skipUnless(find_spec("torch") and find_spec("pyretechnics"), "requires torch and pyretechnics")
class Crews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pandion.geographic_family import build_synthetic_cems_fixture, generate_geographic_scenario
        from pandion.geographic_ppo import with_fleet, with_water_model
        cls.crossplay = import_module("experiments.teams.crossplay")
        fixture = build_synthetic_cems_fixture("EMSR578", utm_zone=31, rows=25, cols=25)
        made = generate_geographic_scenario(fixture, index=0, split="development", window_rows=15, window_cols=15, horizon_s=1500.0)
        cls.scenario = with_water_model(with_fleet([made], 2), {"burning_cells": True, "max_stacked_drops": None})[0]
        cls.models = {name: cls.build(seed) for seed, name in enumerate(("v1", "v2"))}
        cls.shared = {"input_mode": "cells", "imagery_dir": None, "include_ros": False, "include_thermal": False, "measured_intensity": True}

    @classmethod
    def build(cls, seed, wait=-1e3):
        """A network with random weights that always waits, or never does if it can do something else."""
        import torch
        from pandion.geographic_ppo import build_policy_model
        torch.manual_seed(seed)
        model = build_policy_model(cls.scenario, input_mode="cells", measured_intensity=True, action_mode="frontier", action_features=True, action_skip=True)
        with torch.no_grad():
            for name, value in model.named_parameters():
                if "actor_head" in name or "target_skip" in name:
                    value.add_(0.3 * torch.randn_like(value))
            model.global_actor_head.bias[0] = wait
        return model.eval()

    def fly(self, crew, blind=False):
        import torch
        with patch.dict(self.crossplay._MODELS, self.models), torch.no_grad():
            return self.crossplay.fly(self.scenario, crew, blind, self.shared)

    def test_a_pure_crew_repeats_the_usual_flight(self):
        import torch
        from pandion.geographic_ppo import rollout_geographic
        with torch.no_grad():
            for name, model in self.models.items():
                _, metrics = rollout_geographic(model, self.scenario, deterministic=True, input_mode="cells", measured_intensity=True,
                                                skip_forced=True, drop_bonus_per_cell=0.0)
                self.assertEqual(self.fly((name, name))["ha"], metrics["final_burned_ha"])

    def test_each_network_orders_only_its_own_aircraft(self):
        with patch.dict(self.models, {"v2": self.build(5, wait=1e3)}):
            both, mixed, alone = (self.fly(crew)["drops"] for crew in (("v1", "v1"), ("v1", "v2"), ("v2", "v2")))
        self.assertEqual(alone, 0)
        self.assertGreater(mixed, 0)
        self.assertGreater(both, mixed)

    def test_a_blind_crew_gets_the_inputs_of_a_flight_without_others(self):
        """The cells that the other aircraft has taken tell where it is going, so they cannot be missing from the inputs."""
        from pandion.team_model import alone, claimed_cells
        inputs, make = [], self.crossplay.make_input_tensorizer
        sees = make(self.scenario, focus_slots=True, frontier=True, action_features=True, **self.shared)

        def recording(*args, **options):
            tensorizer = make(*args, **options)
            to_torch = tensorizer.to_torch
            tensorizer.to_torch = lambda observation: inputs.append((observation, to_torch(observation))) or inputs[-1][1]
            return tensorizer
        with patch.object(self.crossplay, "make_input_tensorizer", recording):
            self.fly(("v1", "v1"), True)
        self.assertGreater(sum(bool(claimed_cells(observation)) for observation, _ in inputs), 3)
        for observation, given in inputs:
            for mine, reference in zip(given, sees.to_torch(alone(observation)), strict=True):
                self.assertTrue(mine.equal(reference))

    def test_a_stopped_flight_goes_on_and_new_crews_are_added(self):
        class Here:  # a pool in this process
            def __init__(self, *_): pass
            def __enter__(self): return self
            def __exit__(self, *_): pass
            imap_unordered = staticmethod(map)
        flown = []

        def task(item):
            flown.append((item[0]["scenario_id"], tuple(item[-1])))
            return {"scenario_id": item[0]["scenario_id"], "activation_id": "A", **{crew: {"ha": 1.0} for crew in item[-1]}}
        with TemporaryDirectory() as folder:
            wanted, output = Path(folder, "wanted.json"), Path(folder, "rows.json")
            wanted.write_text(json.dumps(["b", "a"]))
            for crews in (["v1+v1"], ["v1+v1"], ["v1+v1", "v1 blind"]):
                with (patch.object(self.crossplay, "get_context", lambda _: type("", (), {"Pool": Here})), patch.object(self.crossplay, "task", task),
                      patch.object(self.crossplay, "recorded", lambda runs, ids: ([{"scenario_id": i} for i in ids], {}, {}, Path())),
                      patch("sys.argv", ["crossplay", "--scenarios", str(wanted), "--output", str(output), "--crews", *crews]), redirect_stdout(io.StringIO())):
                    self.crossplay.main()
            rows = json.loads(output.read_text())
        self.assertEqual(flown, [("b", ("v1+v1",)), ("a", ("v1+v1",)), ("b", ("v1 blind",)), ("a", ("v1 blind",))])
        self.assertEqual([(row["scenario_id"], "v1+v1" in row, "v1 blind" in row) for row in rows], [("a", True, True), ("b", True, True)])

    def test_finished_flights_are_not_overwritten(self):
        with TemporaryDirectory() as folder:
            output, wanted = Path(folder, "rows.json"), Path(folder, "wanted.json")
            output.write_text("[1]")
            wanted.write_text("[]")
            for name, options in (("experiments.ceiling.search", ["--family", folder, "--activations", "EMSR578"]),
                                  ("experiments.joint-decision.fly", ["--runs", folder, "--activations", "EMSR578"]),
                                  ("experiments.what-networks-do.describe", ["--runs", folder, "--scenarios", str(wanted)]),
                                  ("experiments.what-networks-do.waits", ["--runs", folder, "--scenarios", str(wanted)])):
                error = io.StringIO()
                with self.subTest(name), patch("sys.argv", [name, "--output", str(output), *options]), redirect_stderr(error):
                    with self.assertRaises(SystemExit):
                        import_module(name).main()
                    self.assertIn("already exists", error.getvalue())
            self.assertEqual(output.read_text(), "[1]")

    def test_a_blind_crew_does_not_see_the_other_aircraft(self):
        from pandion.policy_inputs import GeographicInputTensorizer
        fleet, seen = slice(-GeographicInputTensorizer.FLEET_VECTOR, None), {}
        for blind in (False, True):
            inputs, forward = [], type(self.models["v1"]).forward
            with patch.object(type(self.models["v1"]), "forward", lambda model, *x, **k: inputs.append(x) or forward(model, *x, **k)):  # noqa: B023
                self.fly(("v1", "v1"), blind)
            seen[blind] = inputs
        self.assertTrue(any(x[1][0, fleet].any() for x in seen[False]))
        self.assertFalse(any(x[1][0, fleet].any() for x in seen[True]))

    def test_a_network_waits_only_when_waiting_beats_everything_else_together(self):
        import torch
        waits = import_module("experiments.what-networks-do.waits")
        mask, split = torch.tensor([True, False, True, True, True]), torch.tensor([0.4, 0.9, 0.1, 0.3, 0.2]).log()
        self.assertEqual([waits.choose(split, mask, way, True) for way in waits.WAYS], [0, 3, 3])
        self.assertEqual([waits.choose(split, mask, way, False) for way in waits.WAYS], [0, 3, 0])
        sure = torch.tensor([0.7, 0.9, 0.05, 0.15, 0.1]).log()
        self.assertEqual([waits.choose(sure, mask, way, True) for way in waits.WAYS], [0, 0, 3])
        only = torch.tensor([True, False, False, False, False])
        self.assertEqual([waits.choose(sure, only, way, True) for way in waits.WAYS], [0, 0, 0])

    def test_the_way_of_choosing_changes_the_flight_only_where_it_should(self):
        import torch
        waits = import_module("experiments.what-networks-do.waits")
        idle = self.build(5, wait=1e3)
        with patch.dict(waits._MODELS, {"v1": self.models["v1"], "v2": idle}), torch.no_grad():
            flown = {(name, way): waits.fly(self.scenario, name, way, self.shared) for name in ("v1", "v2") for way in waits.WAYS}
        self.assertEqual(flown["v1", "published"]["ha"], self.fly(("v1", "v1"))["ha"])
        self.assertEqual([flown["v2", way]["drops"] for way in ("published", "majority")], [0, 0])
        self.assertGreater(flown["v2", "published"]["waits"], 0)
        self.assertGreater(flown["v2", "never"]["drops"], 0)
        self.assertEqual(flown["v2", "never"]["waits"], 0)


if __name__ == "__main__":
    unittest.main()
