import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch

from physics import Cell, DTYPE, PairMLP, State, initial, lennard_jones, verlet
from run import parse_args, run


class ExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_equilibrium_and_cutoff(self):
        r = torch.tensor([1, 2**(1/6), 2.5, 3], dtype=DTYPE)
        u, f = lennard_jones(r)
        torch.testing.assert_close(u, r.new_tensor([0, -1, 0, 0]))
        torch.testing.assert_close(f, r.new_tensor([24, 0, 0, 0]))

    def test_cartesian_gradient_and_momentum(self):
        # Include a boundary-crossing contact and a pair in the taper region.
        cell = Cell(3, 7)
        pos = torch.tensor([[0.1, 1], [6.1, 1.2], [2.3, 0.9]], dtype=DTYPE)
        h = 1e-6
        for model in (None, PairMLP()):
            _, force = cell.evaluate(pos, model)
            torch.testing.assert_close(force.sum(0), torch.zeros(2, dtype=DTYPE))
            for idx in range(pos.numel()):
                offset = torch.zeros_like(pos)
                offset.view(-1)[idx] = h
                minus = cell.evaluate(pos - offset, model)[0]
                plus = cell.evaluate(pos + offset, model)[0]
                self.assertAlmostEqual(force.view(-1)[idx].item(), ((minus - plus)/(2*h)).item(), places=6)

    def test_periodic_translation_and_permutation(self):
        cell, pos, _ = initial(7, 0.7, 0.35, 12)
        energy, force = cell.evaluate(pos)
        new_energy, new_force = cell.evaluate((pos.flip(0) + 2).remainder(cell.length))
        torch.testing.assert_close(energy, new_energy)
        torch.testing.assert_close(force, new_force.flip(0))

    def test_verlet_conservation(self):
        cell, pos, vel = initial(7, 0.7, 0.35, 12)
        state = State(pos, vel, *cell.evaluate(pos))
        e0 = state.energy()
        for _ in range(250):
            state = verlet(cell, state, 0.002)
            self.assertLess(abs(state.energy() - e0) / len(pos), 1e-4)
        torch.testing.assert_close(state.vel.sum(0), torch.zeros(2, dtype=DTYPE))

    def test_domain_guard(self):
        with self.assertRaises(ValueError):
            Cell(2, 7).evaluate(torch.zeros((2, 2), dtype=DTYPE))
        with self.assertRaises(ValueError):
            Cell(2, 5)

    def test_train_and_run(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            out = Path(folder)
            run(parse_args(["--steps", "23", "--stride", "10", "--output", folder]))
            metrics = json.loads((out / "metrics.json").read_text())
            self.assertLess(metrics["force_component_mae"], 0.02)
            self.assertLess(metrics["energy_mae_per_atom"], 0.002)
            frames = json.loads((out / "trajectory.json").read_text())
            self.assertEqual([frame["step"] for frame in frames], [0, 10, 20, 23])
            self.assertEqual(frames[0]["lj"], frames[0]["mlp"])
            self.assertNotIn("__EXPERIMENT__", (out / "report.html").read_text())
            with (out / "dynamics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 24)
            self.assertEqual(float(rows[0]["position_rmsd"]), 0)
            model = PairMLP()
            model.load_state_dict(torch.load(out / "model.pt", weights_only=True))
            cell, pos, _ = initial(10, 0.7, 0.35, 142)
            self.assertAlmostEqual(cell.evaluate(pos, model)[0].item(), float(rows[0]["mlp_U"]))


if __name__ == "__main__":
    unittest.main()
