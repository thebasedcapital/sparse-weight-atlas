"""Sparse Weight Atlas (SWA) adapter for `wsp-compiler` LoopedTransformerRuntime models.

Exports compiled weight-space programs into SWA's canonical `weights.npz` schema
(`layer: int16`, `matrix: int8` [0=c_fc/W1.T, 1=c_proj/W2.T], `row: int32`, `col: int32`,
`value: float32`) and provides `WSPReplayer` implementing SWA's `load_slice`, `ce_base`,
`ablate`, `ablate_one`, and `wid_index` contract under loop-shared weight ablation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def export_wsp_weights(
    runtime: Any,
    out_npz_path: str | Path | None = None,
    eps: float = 0.0,
) -> dict[str, np.ndarray]:
    """Export nonzero MLP weights from a `LoopedTransformerRuntime` to SWA's `weights.npz` schema.

    `wsp-compiler` stores `W1: [D, d_mlp]` and `W2: [d_mlp, D]` (right-multiplied: `h @ W1`),
    which are the exact transposes of SWA's `c_fc: [d_mlp, D]` (`matrix=0`) and
    `c_proj: [D, d_mlp]` (`matrix=1`). Therefore SWA `(row, col)` corresponds to
    `W1[col, row]` for `matrix=0` and `W2[col, row]` for `matrix=1`.
    """
    layers: list[np.ndarray] = []
    matrices: list[np.ndarray] = []
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []

    for L, layer_mod in enumerate(runtime.layers):
        for mat_id, raw_w in ((0, layer_mod.W1), (1, layer_mod.W2)):
            w_swa = raw_w.detach().cpu().numpy().T
            nz_r, nz_c = np.nonzero(np.abs(w_swa) > eps)
            n = len(nz_r)
            if n == 0:
                continue
            layers.append(np.full(n, L, dtype=np.int16))
            matrices.append(np.full(n, mat_id, dtype=np.int8))
            rows.append(nz_r.astype(np.int32))
            cols.append(nz_c.astype(np.int32))
            values.append(w_swa[nz_r, nz_c].astype(np.float32))

    if layers:
        data = {
            "layer": np.concatenate(layers),
            "matrix": np.concatenate(matrices),
            "row": np.concatenate(rows),
            "col": np.concatenate(cols),
            "value": np.concatenate(values),
        }
    else:
        data = {
            "layer": np.zeros(0, dtype=np.int16),
            "matrix": np.zeros(0, dtype=np.int8),
            "row": np.zeros(0, dtype=np.int32),
            "col": np.zeros(0, dtype=np.int32),
            "value": np.zeros(0, dtype=np.float32),
        }

    if out_npz_path is not None:
        out_path = Path(out_npz_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **data)

    return data


class WSPReplayer:
    """SWA-compatible exact ablation replayer for `wsp-compiler` `LoopedTransformerRuntime`.

    Unlike a single-pass GPT model, a looped transformer reuses every layer weight across all
    `num_loops` iterations. Ablating a weight `wid = (L, mat, row, col)` zeros that entry
    across all loop iterations simultaneously and restores it immediately after the forward pass.
    """

    def __init__(
        self,
        runtime: Any,
        slices_x: Sequence[torch.Tensor],
        slices_y: Sequence[torch.Tensor],
        *,
        num_loops: int,
        early_stop_tol: float | None = None,
        eps: float = 0.0,
        device: str | torch.device | None = None,
    ) -> None:
        if len(slices_x) == 0 or len(slices_x) != len(slices_y):
            raise ValueError("slices_x and slices_y must be non-empty sequences of equal length")
        self.runtime = runtime
        self.device = torch.device(device) if device is not None else runtime.emb_char.device
        self.runtime.to(self.device)
        self.runtime.eval()

        self.slices_x = [x.to(self.device) for x in slices_x]
        self.slices_y = [y.to(self.device, dtype=torch.long) for y in slices_y]
        self.num_loops = int(num_loops)
        self.early_stop_tol = early_stop_tol

        self.weights = export_wsp_weights(self.runtime, eps=eps)
        self.n_weights = int(len(self.weights["layer"]))

        self._slice_k: int | None = None
        self._x: torch.Tensor | None = None
        self._y: torch.Tensor | None = None
        self._base_logits: torch.Tensor | None = None
        self._base_ce: torch.Tensor | None = None

    @torch.no_grad()
    def _forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.runtime(x, num_loops=self.num_loops, early_stop_tol=self.early_stop_tol)

    @staticmethod
    def _per_token_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        B, T, V = logits.shape
        return F.cross_entropy(
            logits.reshape(B * T, V),
            targets.reshape(B * T),
            reduction="none",
        ).reshape(B, T)

    @torch.no_grad()
    def load_slice(self, k: int) -> None:
        self._slice_k = int(k)
        self._x = self.slices_x[self._slice_k]
        self._y = self.slices_y[self._slice_k]
        self._base_logits = self._forward_logits(self._x)
        self._base_ce = self._per_token_ce(self._base_logits, self._y)

    def _require_slice(self) -> None:
        if self._slice_k is None or self._x is None or self._y is None or self._base_ce is None:
            raise RuntimeError("Call load_slice(k) before ce_base() or ablate()")

    def ce_base(self) -> torch.Tensor:
        self._require_slice()
        assert self._base_ce is not None
        return self._base_ce.clone()

    def wid_index(self) -> dict[tuple[int, int, int, int], int]:
        w = self.weights
        return {
            (int(w["layer"][i]), int(w["matrix"][i]), int(w["row"][i]), int(w["col"][i])): i
            for i in range(self.n_weights)
        }

    @torch.no_grad()
    def ablate(
        self,
        wids: torch.Tensor | Sequence[int],
        restore: torch.Tensor | None = None,
        want_kl: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Ablate each weight id in `wids` across all loop iterations and return `[K, B, T]` CE.

        If `restore` (`[B, T]` bool tensor) is provided, positions where `restore == True`
        preserve the baseline logits/CE (matching SWA's G1 invariance contract).
        """
        self._require_slice()
        assert self._x is not None and self._y is not None
        assert self._base_logits is not None and self._base_ce is not None

        wid_list = [int(i) for i in (wids.tolist() if isinstance(wids, torch.Tensor) else wids)]
        K = len(wid_list)
        B, T = self._y.shape

        if restore is not None:
            restore_mask = restore.to(device=self.device, dtype=torch.bool)
            if restore_mask.shape != (B, T):
                raise ValueError(f"restore must have shape {(B, T)}, got {tuple(restore_mask.shape)}")
        else:
            restore_mask = None

        ce_out = torch.empty((K, B, T), device=self.device, dtype=self._base_ce.dtype)
        kl_out = (
            torch.empty((K, B, T), device=self.device, dtype=self._base_ce.dtype)
            if want_kl
            else None
        )

        base_log_p = F.log_softmax(self._base_logits, dim=-1) if want_kl else None
        base_p = base_log_p.exp() if base_log_p is not None else None

        w_layer = self.weights["layer"]
        w_mat = self.weights["matrix"]
        w_row = self.weights["row"]
        w_col = self.weights["col"]

        for idx, wid in enumerate(wid_list):
            if wid < 0 or wid >= self.n_weights:
                raise IndexError(f"wid {wid} out of range [0, {self.n_weights})")
            L = int(w_layer[wid])
            mat = int(w_mat[wid])
            row = int(w_row[wid])
            col = int(w_col[wid])

            layer_mod = self.runtime.layers[L]
            buf = layer_mod.W1 if mat == 0 else layer_mod.W2
            saved = buf[col, row].clone()
            try:
                buf[col, row] = 0.0
                abl_logits = self._forward_logits(self._x)
            finally:
                buf[col, row] = saved

            if restore_mask is not None:
                eff_logits = torch.where(restore_mask.unsqueeze(-1), self._base_logits, abl_logits)
            else:
                eff_logits = abl_logits

            ce_out[idx] = self._per_token_ce(eff_logits, self._y)
            if want_kl and kl_out is not None and base_log_p is not None and base_p is not None:
                abl_log_p = F.log_softmax(eff_logits, dim=-1)
                kl = (base_p * (base_log_p - abl_log_p)).sum(dim=-1).clamp_min(0.0)
                if restore_mask is not None:
                    kl = torch.where(restore_mask, torch.zeros_like(kl), kl)
                kl_out[idx] = kl

        if want_kl:
            assert kl_out is not None
            return ce_out, kl_out
        return ce_out

    def ablate_one(
        self, wid: int, want_kl: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        res = self.ablate([wid], restore=None, want_kl=want_kl)
        if want_kl:
            ce, kl = res  # type: ignore[misc]
            return ce[0], kl[0]
        return res[0]  # type: ignore[index]
