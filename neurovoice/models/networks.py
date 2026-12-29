"""The four models: RNN, LSTM, graph network and a fusion of all three.

They share one interface. Give any of them a batch shaped
(batch, frames, features) and you get one logit per item back. `embed()` gives
you the vector from just before the final classifier.

The graph layer is written in plain PyTorch. Our graphs only have about 30
nodes, so dense matrices are fine and we avoid another dependency.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig


class AttentivePool(nn.Module):
    """Squash a sequence into one vector, paying more attention to some steps.

    It returns both the weighted mean and the weighted standard deviation,
    because how *irregular* a voice is can matter as much as its average.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))
        self.last_weights: torch.Tensor | None = None  # handy for inspection

    def forward(self, h):
        weights = torch.softmax(self.score(h), dim=1)
        self.last_weights = weights.detach().squeeze(-1)

        mean = (weights * h).sum(1)
        variance = (weights * (h - mean[:, None]) ** 2).sum(1)
        return torch.cat([mean, torch.sqrt(variance.clamp_min(1e-6))], dim=-1)


class FrameProjector(nn.Module):
    """A small convolution in front of the recurrent layers.

    It picks up very local patterns and halves the sequence length, which makes
    life easier for the RNN that follows.
    """

    def __init__(self, in_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(in_dim, hidden, kernel_size=5, stride=2, padding=2)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # Conv1d wants (batch, channels, time), so swap there and back.
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.drop(F.gelu(self.norm(h)))


class Classifier(nn.Module):
    """Base class: subclasses implement embed(), and we add the output head."""

    embed_dim: int

    def _make_head(self, dropout: float):
        self.head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def embed(self, x):
        raise NotImplementedError

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(-1)


class RecurrentClassifier(Classifier):
    """Bidirectional RNN or LSTM, chosen by `cell`."""

    def __init__(self, in_dim: int, cfg: ModelConfig, cell: str):
        super().__init__()
        rnn_class = {"rnn": nn.RNN, "lstm": nn.LSTM}[cell]
        self.project = FrameProjector(in_dim, cfg.hidden, cfg.dropout)
        self.rnn = rnn_class(
            cfg.hidden, cfg.hidden, cfg.layers, batch_first=True, bidirectional=True,
            dropout=cfg.dropout if cfg.layers > 1 else 0.0,
        )
        self.pool = AttentivePool(2 * cfg.hidden)   # 2x for the two directions
        self.embed_dim = 4 * cfg.hidden             # and 2x again for mean + std
        self._make_head(cfg.dropout)

        if cell == "lstm":
            self._open_forget_gates()

    def _open_forget_gates(self):
        """Start the LSTM off remembering things rather than forgetting them.

        The usual advice is a forget-gate bias of 1. PyTorch adds two bias
        vectors together, so we set each one to 0.5.
        """
        for name, param in self.rnn.named_parameters():
            if "bias" in name:
                n = param.numel()
                param.data[n // 4: n // 2].fill_(0.5)  # second quarter = forget gate

    def embed(self, x):
        out, _ = self.rnn(self.project(x))
        return self.pool(out)


def build_adjacency(nodes: torch.Tensor, knn: int) -> torch.Tensor:
    """Decide which graph nodes are connected.

    Every node links to itself, to its neighbours in time, and to the `knn`
    other nodes that sound most like it. Returns a boolean matrix of shape
    (batch, nodes, nodes).
    """
    batch_size, n_nodes, _ = nodes.shape
    index = torch.arange(n_nodes, device=nodes.device)
    chain = (index[:, None] - index[None, :]).abs() <= 1  # self + neighbours in time

    unit = F.normalize(nodes, dim=-1)
    similarity = unit @ unit.transpose(1, 2)  # cosine similarity
    # Don't waste a "similar" edge on a node that's already connected.
    similarity = similarity.masked_fill(chain[None], float("-inf"))

    k = min(knn, max(n_nodes - 3, 0))
    adjacency = chain[None].expand(batch_size, n_nodes, n_nodes).clone()
    if k:
        adjacency.scatter_(2, similarity.topk(k, dim=-1).indices, True)

    # Make every edge go both ways.
    return adjacency | adjacency.transpose(1, 2)


class GraphAttention(nn.Module):
    """One multi-head graph attention layer (Velickovic et al., 2018)."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        if dim % heads:
            raise ValueError("hidden must be divisible by gat_heads")
        self.heads = heads
        self.d = dim // heads  # size of each head
        self.W = nn.Linear(dim, dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.d))
        self.a_dst = nn.Parameter(torch.empty(heads, self.d))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, adj):
        batch_size, n_nodes, _ = h.shape
        z = self.W(h).view(batch_size, n_nodes, self.heads, self.d)

        # Score every (receiver, sender) pair, separately for each head.
        receiver = (z * self.a_dst).sum(-1).permute(0, 2, 1)[:, :, :, None]
        sender = (z * self.a_src).sum(-1).permute(0, 2, 1)[:, :, None, :]
        scores = F.leaky_relu(receiver + sender, 0.2)

        # Unconnected pairs get -inf, so softmax gives them zero weight.
        scores = scores.masked_fill(~adj[:, None], float("-inf"))
        attention = self.drop(torch.softmax(scores, dim=-1))

        messages = attention @ z.permute(0, 2, 1, 3)
        messages = messages.permute(0, 2, 1, 3).reshape(batch_size, n_nodes, -1)
        return self.norm(h + F.elu(messages))  # residual connection


class GraphClassifier(Classifier):
    """Treats a segment as a graph of short windows.

    Edges join windows that are next to each other in time, or that sound
    alike, so the model can compare the same sound made at different moments.
    """

    def __init__(self, in_dim: int, cfg: ModelConfig):
        super().__init__()
        self.node_frames = cfg.node_frames
        self.knn = cfg.knn
        self.encode = nn.Sequential(
            nn.Linear(2 * in_dim, cfg.hidden),
            nn.GELU(),
            nn.LayerNorm(cfg.hidden),
            nn.Dropout(cfg.dropout),
        )
        self.layers = nn.ModuleList(
            GraphAttention(cfg.hidden, cfg.gat_heads, cfg.dropout) for _ in range(cfg.layers)
        )
        self.pool = AttentivePool(cfg.hidden)
        self.embed_dim = 2 * cfg.hidden
        self._make_head(cfg.dropout)

    def nodes(self, x):
        """Describe each window by the mean and spread of its features."""
        batch_size, n_frames, n_features = x.shape
        n_nodes = n_frames // self.node_frames
        windows = x[:, : n_nodes * self.node_frames].reshape(
            batch_size, n_nodes, self.node_frames, n_features
        )
        return torch.cat([windows.mean(2), windows.std(2, unbiased=False)], dim=-1)

    def embed(self, x):
        raw = self.nodes(x)
        # The graph is built from the raw values; no gradient flows through it.
        adj = build_adjacency(raw.detach(), self.knn)
        h = self.encode(raw)
        for layer in self.layers:
            h = layer(h, adj)
        return self.pool(h)


class FusionClassifier(Classifier):
    """Runs all three models and lets a small gate decide how much to trust each."""

    def __init__(self, in_dim: int, cfg: ModelConfig):
        super().__init__()
        self.branches = nn.ModuleDict({
            "rnn": RecurrentClassifier(in_dim, cfg, "rnn"),
            "lstm": RecurrentClassifier(in_dim, cfg, "lstm"),
            "gnn": GraphClassifier(in_dim, cfg),
        })
        self.embed_dim = 2 * cfg.hidden
        # The branches produce different sizes, so bring them to a common one.
        self.align = nn.ModuleDict({
            name: nn.Linear(branch.embed_dim, self.embed_dim)
            for name, branch in self.branches.items()
        })
        self.gate = nn.Linear(3 * self.embed_dim, 3)
        self.last_gates: torch.Tensor | None = None  # handy for inspection
        self._make_head(cfg.dropout)

    def embed(self, x):
        embeddings = [
            torch.tanh(self.align[name](branch.embed(x)))
            for name, branch in self.branches.items()
        ]
        gates = torch.softmax(self.gate(torch.cat(embeddings, dim=-1)), dim=-1)
        self.last_gates = gates.detach()
        return (torch.stack(embeddings, dim=1) * gates[..., None]).sum(1)


def build_model(name: str, in_dim: int, cfg: ModelConfig) -> Classifier:
    if name in ("rnn", "lstm"):
        return RecurrentClassifier(in_dim, cfg, name)
    if name == "gnn":
        return GraphClassifier(in_dim, cfg)
    if name == "fusion":
        return FusionClassifier(in_dim, cfg)
    raise ValueError(f"unknown model: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
