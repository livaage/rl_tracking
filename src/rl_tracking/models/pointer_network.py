from typing import Optional

from torch import nn
import torch


class PointerNetwork(nn.Module):
    """Pointer network for scoring candidate hits and predicting propagation."""

    def __init__(
        self,
        state_dim: int = 4,
        hit_dim: int = 4,
        hidden_dim: int = 256,
        layer_dim: int = 5,
        coord_dim: int = 3,
        augment_with_mu_deltas: bool = True,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.hit_dim = hit_dim
        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim
        self.coord_dim = coord_dim
        self.augment_with_mu_deltas = augment_with_mu_deltas and coord_dim > 0

        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim + layer_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.state_projection = nn.Linear(hidden_dim, hidden_dim)

        self.hit_encoder = nn.Sequential(
            nn.Linear(
                hit_dim + (coord_dim + 1 if self.augment_with_mu_deltas else 0),
                hidden_dim,
            ),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.hit_projection = nn.Linear(hidden_dim, hidden_dim)
        self.hit_input_dim = (
            hit_dim + coord_dim + 1 if self.augment_with_mu_deltas else hit_dim
        )

        if coord_dim > 0:
            self.mu_head = nn.Linear(hidden_dim, coord_dim)
            self.log_var_head = nn.Linear(hidden_dim, coord_dim)
        else:
            self.mu_head = None
            self.log_var_head = None

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        state: torch.Tensor,
        hit_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        layer_embedding: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        squeeze_output = False
        if state.dim() == 1:
            state = state.unsqueeze(0)
            hit_features = hit_features.unsqueeze(0)
            if layer_embedding is not None and layer_embedding.dim() == 1:
                layer_embedding = layer_embedding.unsqueeze(0)
            squeeze_output = True

        batch_size = state.shape[0]
        num_hits = hit_features.shape[1]

        if layer_embedding is None:
            layer_embedding = state.new_zeros(batch_size, self.layer_dim)
        else:
            if layer_embedding.dim() == 1:
                layer_embedding = layer_embedding.unsqueeze(0)
            layer_embedding = layer_embedding.to(state.dtype)

        max_hits = min(num_hits, 20)
        hit_features = hit_features[:, :max_hits]
        if mask is not None:
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            mask = mask[:, :max_hits]

        state_input = torch.cat([state, layer_embedding], dim=-1)
        state_hidden = self.state_encoder(state_input)
        state_query = self.state_projection(state_hidden)

        mu = None
        log_var = None
        if self.coord_dim > 0:
            mu = self.mu_head(state_query)
            log_var = self.log_var_head(state_query)
            log_var = torch.clamp(log_var, min=-10.0, max=5.0)

        hit_input = hit_features
        if self.augment_with_mu_deltas and mu is not None:
            mu_expanded = mu.unsqueeze(1)
            coords = hit_features[..., : self.coord_dim]
            deltas = coords - mu_expanded
            delta_norm = torch.norm(deltas, dim=-1, keepdim=True)
            hit_input = torch.cat([hit_features, deltas, delta_norm], dim=-1)

        hit_hidden = self.hit_encoder(
            hit_input.contiguous().view(-1, self.hit_input_dim)
        )
        hit_keys = self.hit_projection(hit_hidden).view(
            batch_size, max_hits, self.hidden_dim
        )

        scores = torch.sum(
            state_query.unsqueeze(1) * hit_keys, dim=-1
        ) / (self.hidden_dim**0.5)
        scores = torch.clamp(scores, min=-10.0, max=50.0)

        if mask is not None:
            mask = mask.to(dtype=torch.bool)
            if mask.shape[1] < scores.shape[1]:
                padding = torch.zeros(
                    (mask.shape[0], scores.shape[1] - mask.shape[1]),
                    dtype=torch.bool,
                    device=mask.device,
                )
                mask = torch.cat([mask, padding], dim=1)
            mask = mask[:, : scores.shape[1]]
            scores = scores.masked_fill(~mask, -100.0)

        if squeeze_output:
            scores = scores.squeeze(0)

        if not return_aux or self.coord_dim <= 0:
            return scores

        if squeeze_output:
            mu = mu.squeeze(0)
            log_var = log_var.squeeze(0)

        return scores, mu, log_var

