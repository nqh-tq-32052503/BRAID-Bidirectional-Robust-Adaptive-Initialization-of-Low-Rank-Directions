from functools import partial
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALayer(nn.Module):
    """Low-Rank Adaptation layer with Bidirectional Robust Adaptive Initialization (BRAID).

    Captures forward input activation covariance (Sigma_t) and backward output-gradient
    covariance (S_t) to construct bidirectional task signatures and solve for a
    stability-plasticity-aware initialization subspace for subsequent tasks.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rank: int,
        alpha: float,
        pos: str = "",
        layer: int = 0,
        n_outer: int = 1,
        scaling_factor: float = 0.5,
        dual_lr_ratio: float = 0.5,
        eps: float = 1e-12,
        hedge_scale: float = 1.0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.alpha = alpha
        self.n_outer = n_outer
        self.scaling_factor = scaling_factor
        self.dual_lr_ratio = dual_lr_ratio
        self.eps = eps
        self.hedge_scale = hedge_scale

        self.lora_A = nn.ModuleList([nn.Linear(in_dim, self.rank, bias=False)])
        self.lora_B = nn.ModuleList([nn.Linear(self.rank, out_dim, bias=False)])

        nn.init.kaiming_uniform_(self.lora_A[0].weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B[0].weight)
        self.task_id = 0
        self.old_weight = torch.zeros(out_dim, in_dim)
        self.pos = pos
        self.layer = layer
        self._last_F: Optional[torch.Tensor] = None

        # Forward activation second-moment statistics (Sigma_t) and sample counts
        self.task_A = {}
        self.task_count_A = {}
        # Backward output-gradient second-moment statistics (S_t) and sample counts
        self.task_S = {}
        self.task_count_S = {}

        self.hook_handles = []
        self._register_hooks()

    def advance_task(self, task_id: int, hedge_scale: Optional[float] = None):
        """Accumulate learned task weights into frozen base delta and allocate new LoRA parameters."""
        if hedge_scale is not None:
            self.hedge_scale = hedge_scale
        lora_A, lora_B = self.lora_A[self.task_id].weight, self.lora_B[self.task_id].weight

        self.old_weight += lora_B @ lora_A
        self.lora_A.append(nn.Linear(self.in_dim, self.rank, bias=False))
        nn.init.kaiming_uniform_(self.lora_A[task_id].weight, a=math.sqrt(5))
        self.lora_B.append(nn.Linear(self.rank, self.out_dim, bias=False))
        nn.init.zeros_(self.lora_B[task_id].weight)
        self.task_id = task_id

    def initialize_lora_a_subspace(self, task_id: int):
        """Initialize the LoRA A-factor for the incoming task using the solved BRAID subspace."""
        with torch.no_grad():
            if self.task_id == 0:
                pass
            else:
                initialized_matrix = self.feature_list.clone()
                initialized_matrix = (
                    initialized_matrix
                    / initialized_matrix.norm()
                    * self.lora_A[task_id].weight.data.norm()
                    * (1 / (self.task_id + 1))
                )
                self.lora_A[task_id].weight.data.copy_(initialized_matrix.T)

    def compute_hedge_lr(
        self, n_old: float, k: float, hedge_scale: Optional[float] = None
    ) -> float:
        """Compute the calibrated Hedge learning rate (eta_w) scaled by hedge_scale."""
        if k <= 0:
            return 0.0
        scale = self.hedge_scale if hedge_scale is None else hedge_scale
        return scale * math.sqrt((8 * math.log(n_old + 1)) / k)

    def normalize_by_trace(self, matrix: torch.Tensor) -> torch.Tensor:
        """Normalize a PSD second-moment matrix to unit trace."""
        trace_t = torch.trace(matrix)
        return matrix / trace_t if trace_t > 0 else matrix

    def matrix_sqrt(self, M: torch.Tensor, eps: float) -> torch.Tensor:
        """Compute the symmetric positive semi-definite square root of matrix M via eigendecomposition."""
        M = M + eps * torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
        eigvals, eigvecs = torch.linalg.eigh(M)
        eigvals = torch.clamp(eigvals, min=eps)
        return eigvecs @ torch.diag(torch.sqrt(eigvals)) @ eigvecs.T

    def solve_adaptive_bidirectional_subspace(
        self,
        task_id: int,
        n_outer: Optional[int] = None,
        scaling_factor: Optional[float] = None,
        eps: Optional[float] = None,
        hedge_scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Algorithm 1: Adaptive Bidirectional Subspace Initialization (BRAID)."""
        n_outer = self.n_outer if n_outer is None else n_outer
        scaling_factor = self.scaling_factor if scaling_factor is None else scaling_factor
        eps = self.eps if eps is None else eps
        hedge_scale = self.hedge_scale if hedge_scale is None else hedge_scale

        S_t = self.task_S[task_id].clone()
        Sigma_t = self.task_A[task_id].clone()
        n_old = task_id
        E_t = self.matrix_sqrt(S_t, eps) @ self.matrix_sqrt(Sigma_t, eps)
        eigenvalues = torch.linalg.eigvalsh(S_t + Sigma_t)
        top_r_sum = torch.sum(eigenvalues[-self.rank:])
        tau = scaling_factor * top_r_sum

        w_S = torch.ones(n_old, device=S_t.device) / n_old
        w_Sig = torch.ones(n_old, device=S_t.device) / n_old
        mu = 0.0
        n_inner_lr = self.compute_hedge_lr(n_old=n_old, k=n_outer, hedge_scale=hedge_scale)
        mu_lr = self.dual_lr_ratio * n_inner_lr
        mu_tracks = []
        plas_tracks = []
        violation_tracks = []

        losses_for_S = []
        losses_for_Sigma = []
        for outer in range(n_outer):
            with torch.no_grad():
                S_old = sum(w_S[i] * self.task_S[i].detach() for i in range(n_old))
                Sig_old = sum(w_Sig[i] * self.task_A[i].detach() for i in range(n_old))

                E_old = self.matrix_sqrt(S_old, eps) @ self.matrix_sqrt(Sig_old, eps)
                M_mu = E_old @ E_old.T - mu * (E_t @ E_t.T)
                U, Sv, Vh = torch.linalg.svd(M_mu, full_matrices=False)
                A_t = U[:, -self.rank:]

                S_loss = torch.stack(
                    [torch.norm(A_t.T @ self.matrix_sqrt(self.task_S[i].detach(), eps), p="fro") ** 2 for i in range(n_old)]
                )
                S_loss_norm = (
                    (S_loss - S_loss.min()) / (S_loss.max() - S_loss.min())
                    if S_loss.max() > S_loss.min()
                    else S_loss
                )
                losses_for_S.append(S_loss_norm)

                Sigma_loss = torch.stack(
                    [torch.norm(self.matrix_sqrt(self.task_A[i].detach(), eps) @ A_t, p="fro") ** 2 for i in range(n_old)]
                )
                Sigma_loss_norm = (
                    (Sigma_loss - Sigma_loss.min()) / (Sigma_loss.max() - Sigma_loss.min())
                    if Sigma_loss.max() > Sigma_loss.min()
                    else Sigma_loss
                )
                losses_for_Sigma.append(Sigma_loss_norm)

                plasticity = torch.norm(A_t.T @ E_t, p="fro") ** 2
                violation = (tau - plasticity).item()

                mu_tracks.append(mu)
                plas_tracks.append(plasticity.cpu().item())
                violation_tracks.append(violation)

            w_S = w_S * torch.exp(n_inner_lr * S_loss_norm)
            w_S = w_S / w_S.sum()
            w_Sig = w_Sig * torch.exp(n_inner_lr * Sigma_loss_norm)
            w_Sig = w_Sig / w_Sig.sum()

            # Dual ascent update for plasticity constraint
            mu = max(0.0, mu + mu_lr * violation)

        with torch.no_grad():
            S_old = sum(w_S[i] * self.task_S[i].detach() for i in range(n_old))
            Sig_old = sum(w_Sig[i] * self.task_A[i].detach() for i in range(n_old))
            E_old = self.matrix_sqrt(S_old, eps) @ self.matrix_sqrt(Sig_old, eps)
            M_mu = E_old @ E_old.T - mu * (E_t @ E_t.T)
            U, Sv, Vh = torch.linalg.svd(M_mu, full_matrices=False)
            A_t = U[:, -self.rank:]

        return A_t

    def compute_subspace_basis(self, task_id: int):
        """Compute the low-interference bidirectional subspace basis after completing task_id."""
        if task_id == 0:
            S = self.task_S[task_id]
            Sigma = self.task_A[task_id]
            E_old = self.matrix_sqrt(S, eps=self.eps) @ self.matrix_sqrt(Sigma, eps=self.eps)
            U, S_vals, Vh = torch.linalg.svd(E_old, full_matrices=False)
            self.feature_list = U[:, -self.rank:]
        else:
            self.feature_list = self.solve_adaptive_bidirectional_subspace(task_id)

    def finalize_task_statistics(self, task_id: int):
        """Normalize per-task forward/backward statistics by trace and update the subspace basis."""
        with torch.no_grad():
            self.task_S[task_id] = self.normalize_by_trace(self.task_S[task_id])
            self.task_A[task_id] = self.normalize_by_trace(self.task_A[task_id])
            self.compute_subspace_basis(task_id=task_id)

    def forward(self, x: torch.Tensor, get_cur_feat: bool = False) -> torch.Tensor:
        lora_A_w, lora_B_w = self.lora_A[self.task_id].weight, self.lora_B[self.task_id].weight
        x_flat = x.view(-1, x.size(-1))
        h = x_flat @ lora_A_w.T

        # Isolate projection output z to capture output gradient g = dL/dz
        z = h @ lora_B_w.T
        if self.training and get_cur_feat:
            def _capture_g_out(grad):
                g = grad.detach().float()
                n = g.shape[0]
                tid = self.task_id
                if tid not in self.task_S:
                    self.task_S[tid] = torch.zeros(self.out_dim, self.out_dim, device=g.device)
                    self.task_count_S[tid] = 0
                old_n = self.task_count_S[tid]
                contrib = g.T @ g
                self.task_S[tid] = (self.task_S[tid] * old_n + contrib) / (old_n + n)
                self.task_count_S[tid] += n

            if z.requires_grad:
                z.register_hook(_capture_g_out)

        z_out = z.view(*x.shape[:-1], self.out_dim)
        self.old_weight = self.old_weight.to(x.device)
        base_out = F.linear(x, self.old_weight)
        result = base_out + z_out
        return result

    def _register_hooks(self):
        handle_fw = self.register_forward_hook(self._forward_hook)
        self.hook_handles.append(handle_fw)

    def _forward_hook(self, module, input, output):
        if not self.training:
            return

        a = input[0].detach().to(torch.float32)
        a = a.view(-1, a.size(-1))
        current_n = a.shape[0]

        if self.task_id not in self.task_A:
            self.task_A[self.task_id] = torch.zeros(self.in_dim, self.in_dim, device=a.device)
            self.task_count_A[self.task_id] = 0

        old_n = self.task_count_A[self.task_id]
        batch_sum_A = a.T @ a
        self.task_A[self.task_id] = (self.task_A[self.task_id] * old_n + batch_sum_A) / (old_n + current_n)
        self.task_count_A[self.task_id] += current_n

    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []


class QkvWithLoRA(nn.Module):
    """QKV projection wrapper adapting specified projections with BRAID LoRA modules."""

    def __init__(
        self,
        qkv: nn.Linear,
        rank: int,
        alpha: float,
        layer: int,
        params: list[str] = ("k", "v"),
        n_outer: int = 1,
        scaling_factor: float = 0.5,
        dual_lr_ratio: float = 0.5,
        eps: float = 1e-12,
        hedge_scale: float = 1.0,
    ):
        super().__init__()
        self.qkv = qkv
        self.dim = qkv.in_features
        self.params = list(params)
        self.layer = layer

        lora_kwargs = dict(
            rank=rank,
            alpha=alpha,
            layer=layer,
            n_outer=n_outer,
            scaling_factor=scaling_factor,
            dual_lr_ratio=dual_lr_ratio,
            eps=eps,
            hedge_scale=hedge_scale,
        )
        if "q" in self.params:
            self.lora_q = LoRALayer(self.dim, self.dim, pos="q", **lora_kwargs)
        if "k" in self.params:
            self.lora_k = LoRALayer(self.dim, self.dim, pos="k", **lora_kwargs)
        if "v" in self.params:
            self.lora_v = LoRALayer(self.dim, self.dim, pos="v", **lora_kwargs)

    def advance_task(self, task_id: int, hedge_scale: Optional[float] = None):
        if hasattr(self, "lora_q"):
            self.lora_q.advance_task(task_id, hedge_scale=hedge_scale)
        if hasattr(self, "lora_k"):
            self.lora_k.advance_task(task_id, hedge_scale=hedge_scale)
        if hasattr(self, "lora_v"):
            self.lora_v.advance_task(task_id, hedge_scale=hedge_scale)

    def update_subspace(self, task_id: int, stage: str):
        if "before" in stage:
            if hasattr(self, "lora_q"):
                self.lora_q.initialize_lora_a_subspace(task_id)
            if hasattr(self, "lora_k"):
                self.lora_k.initialize_lora_a_subspace(task_id)
            if hasattr(self, "lora_v"):
                self.lora_v.initialize_lora_a_subspace(task_id)
        else:
            if hasattr(self, "lora_q"):
                self.lora_q.finalize_task_statistics(task_id)
            if hasattr(self, "lora_k"):
                self.lora_k.finalize_task_statistics(task_id)
            if hasattr(self, "lora_v"):
                self.lora_v.finalize_task_statistics(task_id)

    def forward(self, x: torch.Tensor, get_cur_feat: bool = False) -> torch.Tensor:
        qkv = self.qkv(x)
        if hasattr(self, "lora_q"):
            qkv[:, :, : self.dim] += self.lora_q(x, get_cur_feat=get_cur_feat)
        if hasattr(self, "lora_k"):
            qkv[:, :, self.dim : 2 * self.dim] += self.lora_k(x, get_cur_feat=get_cur_feat)
        if hasattr(self, "lora_v"):
            qkv[:, :, -self.dim :] += self.lora_v(x, get_cur_feat=get_cur_feat)
        return qkv


def apply_lora(args, model: nn.Module):
    """Inject or advance BRAID LoRA modules across Vision Transformer attention blocks."""
    rank = args.r
    list_lora_layers = []
    if args.task_id == 0:
        assign_lora = partial(
            QkvWithLoRA,
            rank=rank,
            alpha=args.alpha,
            params=getattr(args, "params", ["k", "v"]),
            n_outer=getattr(args, "braid_optim_steps", 1),
            scaling_factor=getattr(args, "braid_tau_scaling", 0.5),
            dual_lr_ratio=getattr(args, "braid_dual_lr_ratio", 0.5),
            eps=getattr(args, "braid_matrix_sqrt_eps", 1e-12),
            hedge_scale=getattr(args, "braid_hedge_scale", 1.0),
        )
        for i, block in enumerate(model.blocks):
            block.attn.qkv = assign_lora(block.attn.qkv, layer=i)
    else:
        hedge_scale = getattr(args, "braid_hedge_scale", 1.0)
        for i, block in enumerate(model.blocks):
            block.attn.qkv.advance_task(task_id=args.task_id, hedge_scale=hedge_scale)
    return list_lora_layers


def update_braid_subspace(task_id: int, model: nn.Module, stage: str):
    """Trigger pre-training subspace initialization ('before') or post-training subspace optimization ('after')."""
    for block in model.blocks:
        block.attn.qkv.update_subspace(task_id=task_id, stage=stage)
