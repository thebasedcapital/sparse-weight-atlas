#!/usr/bin/env python3
"""Verification tests for engine/swa/wsp_adapter.py against a real wsp-compiler 1D model."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

from swa.wsp_adapter import WSPReplayer, export_wsp_weights  # noqa: E402


def _build_running_parity_runtime():
    from wsp_compiler import LoopedTransformerRuntime, Program, compile_program

    prog = Program(name="running_parity_1d", vocab=["0", "1"], geometry="1d", max_grid_size=64)
    bit = prog.input_flag("bit", ["1"])
    exists = prog.input_flag("exists", ["0", "1"])
    done = prog.state("done")
    par = prog.state("par")
    left = prog.read_offset_1d("L", -1, [exists, done, par])
    is_first = ~left.exists
    ready = ~done & (is_first | left.done)
    prog.update(done, done | is_first | left.done)
    val_if_first = is_first & bit
    val_if_mid = left.done & (left.par ^ bit)
    prog.update(par, par | (ready & (val_if_first | val_if_mid)))
    prog.readout("0", bias=0.5, weights={par: -1.0})
    prog.readout("1", bias=-0.5, weights={par: 1.0})

    compiled = compile_program(prog)
    return LoopedTransformerRuntime(compiled, dtype=torch.float64)


class TestWSPAdapter(unittest.TestCase):
    def setUp(self) -> None:
        self.rt = _build_running_parity_runtime()
        rng = np.random.default_rng(7)
        self.seq_len = 8
        x_np = rng.integers(0, 2, size=(4, self.seq_len), dtype=np.int64)
        y_np = np.cumsum(x_np, axis=1) % 2
        self.x = torch.tensor(x_np, dtype=torch.long)
        self.y = torch.tensor(y_np, dtype=torch.long)
        self.num_loops = self.seq_len + 4

    def test_export_wsp_weights_schema_and_npz_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "weights.npz"
            data = export_wsp_weights(self.rt, out_npz_path=npz_path)
            self.assertTrue(npz_path.exists())
            loaded = dict(np.load(npz_path))
            self.assertEqual(loaded["layer"].dtype, np.int16)
            self.assertEqual(loaded["matrix"].dtype, np.int8)
            self.assertEqual(loaded["row"].dtype, np.int32)
            self.assertEqual(loaded["col"].dtype, np.int32)
            self.assertEqual(loaded["value"].dtype, np.float32)
            self.assertGreater(len(loaded["layer"]), 0)
            self.assertTrue(set(np.unique(loaded["matrix"]).tolist()).issubset({0, 1}))
            self.assertEqual(len(data["layer"]), len(loaded["layer"]))

    def test_g1_wsp_exactness_restore_and_full_forward_parity(self) -> None:
        rep = WSPReplayer(
            self.rt,
            [self.x],
            [self.y],
            num_loops=self.num_loops,
            early_stop_tol=None,
        )
        rep.load_slice(0)
        ce_base = rep.ce_base()

        preds = self.rt(self.x, num_loops=self.num_loops).argmax(dim=-1)
        self.assertTrue(bool((preds == self.y).all().item()))

        sample_wids = list(range(min(6, rep.n_weights)))
        all_true = torch.ones_like(self.y, dtype=torch.bool)
        all_false = torch.zeros_like(self.y, dtype=torch.bool)

        ce_restored, kl_restored = rep.ablate(sample_wids, restore=all_true, want_kl=True)
        for idx in range(len(sample_wids)):
            self.assertEqual(float((ce_restored[idx] - ce_base).abs().max().item()), 0.0)
            self.assertEqual(float(kl_restored[idx].abs().max().item()), 0.0)

        ce_abl, kl_abl = rep.ablate(sample_wids, restore=all_false, want_kl=True)
        self.assertGreaterEqual(float(kl_abl.min().item()), 0.0)

        for idx, wid in enumerate(sample_wids):
            L = int(rep.weights["layer"][wid])
            mat = int(rep.weights["matrix"][wid])
            row = int(rep.weights["row"][wid])
            col = int(rep.weights["col"][wid])
            buf = self.rt.layers[L].W1 if mat == 0 else self.rt.layers[L].W2
            saved = buf[col, row].clone()
            try:
                buf[col, row] = 0.0
                ref_logits = self.rt(self.x, num_loops=self.num_loops)
            finally:
                buf[col, row] = saved
            B, T, V = ref_logits.shape
            ref_ce = F.cross_entropy(
                ref_logits.reshape(B * T, V), self.y.reshape(B * T), reduction="none"
            ).reshape(B, T)
            max_diff = float((ce_abl[idx] - ref_ce).abs().max().item())
            self.assertLess(max_diff, 1e-12, f"G1-WSP mismatch for wid={wid}: {max_diff}")

    def test_ground_truth_active_vs_dead_weight_calibration(self) -> None:
        layer0 = self.rt.layers[0]
        D, H = layer0.W1.shape
        new_W1 = torch.zeros((D, H + 1), dtype=layer0.W1.dtype)
        new_W1[:, :H] = layer0.W1
        new_W1[0, H] = 1.0
        new_b1 = torch.zeros((H + 1,), dtype=layer0.b1.dtype)
        new_b1[:H] = layer0.b1
        new_W2 = torch.zeros((H + 1, D), dtype=layer0.W2.dtype)
        new_W2[:H, :] = layer0.W2
        layer0.W1 = new_W1
        layer0.b1 = new_b1
        layer0.W2 = new_W2
        layer0.d_mlp = H + 1

        rep = WSPReplayer(self.rt, [self.x], [self.y], num_loops=self.num_loops)
        rep.load_slice(0)
        ce_base = rep.ce_base()
        idx_map = rep.wid_index()

        dead_wid = idx_map[(0, 0, H, 0)]
        ce_dead = rep.ablate_one(dead_wid)
        dead_delta = float((ce_dead - ce_base).abs().max().item())
        self.assertEqual(dead_delta, 0.0, f"Dead weight should have exact 0 delta_CE, got {dead_delta}")

        all_ce = rep.ablate(list(range(rep.n_weights)))
        max_active_delta = float((all_ce - ce_base.unsqueeze(0)).abs().max().item())
        self.assertGreater(max_active_delta, 1e-2, "Expected active compiled parity weights to show clear delta_CE")


if __name__ == "__main__":
    unittest.main()
