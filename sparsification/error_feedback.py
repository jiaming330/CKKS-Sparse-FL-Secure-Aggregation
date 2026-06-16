from typing import Dict
import torch


class StableErrorFeedback:
    """Residual decay + norm clipping for sparse FL updates."""
    def __init__(self, decay: float = 0.5, clip_factor: float = 1.0, eps: float = 1e-12):
        self.decay = float(decay)
        self.clip_factor = float(clip_factor)
        self.eps = float(eps)
        self._buffers: Dict[int, torch.Tensor] = {}

    def compensate(self, client_id: int, raw_update: torch.Tensor) -> torch.Tensor:
        residual = self._buffers.get(client_id)
        if residual is None:
            residual = torch.zeros_like(raw_update.detach().cpu().float())
        return raw_update.detach().cpu().float() + self.decay * residual

    def update(self, client_id: int, raw_update: torch.Tensor, compensated_update: torch.Tensor, sparse_update: torch.Tensor) -> torch.Tensor:
        preliminary = compensated_update.detach().cpu().float() - sparse_update.detach().cpu().float()
        raw_norm = torch.linalg.vector_norm(raw_update.detach().cpu().float(), ord=2)
        residual_norm = torch.linalg.vector_norm(preliminary, ord=2)
        scale = min(1.0, float((self.clip_factor * raw_norm / (residual_norm + self.eps)).item()))
        residual = preliminary * scale
        self._buffers[client_id] = residual
        return residual

    def residual_norm(self, client_id: int) -> float:
        buf = self._buffers.get(client_id)
        if buf is None:
            return 0.0
        return float(torch.linalg.vector_norm(buf.float(), ord=2).item())
