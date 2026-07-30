"""
Layer Normalisation — implemented from scratch.

Mathematical formulation
────────────────────────

LayerNorm stabilises training by re-centering and re-scaling the
activations.  For an input vector x ∈ ℝ^C:

    μ = 1/C · Σ_i x_i                     (mean)
    σ² = 1/C · Σ_i (x_i − μ)²             (variance, biased estimator)
    x̂_i = (x_i − μ) / √(σ² + ε)           (normalise)
    y_i = γ_i · x̂_i + β_i                  (scale & shift)

where γ, β ∈ ℝ^C are learnable parameters and ε is a small constant
for numerical stability.

Why LayerNorm instead of BatchNorm in transformers?
    LayerNorm normalises **across the feature dimension** independently
    for each token, whereas BatchNorm normalises **across the batch
    dimension**.  LayerNorm's per-token normalisation is well-suited
    to variable-length sequences and does not depend on batch size.
"""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Layer normalisation with learnable affine transform.

    Parameters
    ----------
    normalized_shape : int
        The dimension ``C`` of the feature axis to normalise over.
    eps : float
        Small constant for numerical stability (default ``1e-5``).
    elementwise_affine : bool
        If ``True`` (default), learns scale ``γ`` and shift ``β``.
    """

    def __init__(
        self,
        normalized_shape: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

        if elementwise_affine:
            # Learnable scale (gamma) and shift (beta)
            self.gamma = nn.Parameter(torch.ones(normalized_shape))
            self.beta = nn.Parameter(torch.zeros(normalized_shape))
        else:
            self.register_buffer("gamma", torch.ones(normalized_shape))
            self.register_buffer("beta", torch.zeros(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise the last dimension of *x*.

        Parameters
        ----------
        x : torch.Tensor
            Input of any shape where ``x.shape[-1] == normalized_shape``.

        Returns
        -------
        torch.Tensor — same shape as *x*.
        """
        # Mean and biased variance along the last dimension
        mean = x.mean(dim=-1, keepdim=True)            # (..., 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # (..., 1)

        # Normalise
        x_norm = (x - mean) / torch.sqrt(var + self.eps)

        # Scale & shift
        return self.gamma * x_norm + self.beta

    def __repr__(self) -> str:
        return (
            f"LayerNorm({self.normalized_shape}, eps={self.eps})"
        )
