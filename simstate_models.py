import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from simstate_config import D_MODEL, MAX_SEQ_LEN, POI_DIM, POI_SCALE


class PositionalEncoding(nn.Module):
    def __init__(self, d_model=D_MODEL, max_len=MAX_SEQ_LEN):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class STTraj2Vec(nn.Module):
    """Wuhan-real aligned STTraj2Vec backbone.

    Full mode follows step1_train_wuhan_real_condtc.py:
    spatial + temporal embeddings -> positional encoding -> 3 Transformer layers
    -> final MultiheadAttention -> masked mean pooling -> global POI injection.
    """

    def __init__(
        self,
        spatial_vocab_size,
        temporal_vocab_size,
        d_model=D_MODEL,
        nhead=8,
        num_layers=4,
        poi_dim=POI_DIM,
        poi_scale=POI_SCALE,
        use_temporal=True,
        use_poi=True,
    ):
        super().__init__()
        self.use_temporal = use_temporal
        self.use_poi = use_poi
        self.poi_scale = poi_scale
        self.spatial_emb = nn.Embedding(spatial_vocab_size, d_model, padding_idx=0)
        self.temporal_emb = nn.Embedding(temporal_vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model)

        hidden_layers = max(1, num_layers - 1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer_blocks = nn.TransformerEncoder(encoder_layer, num_layers=hidden_layers)
        self.last_attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)

        self.poi_proj = nn.Sequential(
            nn.Linear(poi_dim * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, spatial, temporal, padding_mask, o_poi, d_poi, return_attn=False):
        emb = self.spatial_emb(spatial)
        if self.use_temporal:
            emb = emb + self.temporal_emb(temporal)
        emb = self.pos_encoder(emb)

        h_hidden = self.transformer_blocks(emb, src_key_padding_mask=padding_mask)
        h, attn_weights = self.last_attention(
            query=h_hidden,
            key=h_hidden,
            value=h_hidden,
            key_padding_mask=padding_mask,
            need_weights=True,
        )

        valid_mask = (~padding_mask).float().unsqueeze(-1)
        z_global = (h * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1e-9)

        if self.use_poi:
            poi_feat = self.poi_proj(torch.cat([o_poi, d_poi], dim=-1))
            z_global = z_global + self.poi_scale * poi_feat

        if return_attn:
            node_importance = attn_weights.mean(dim=1)
            return h, z_global, node_importance
        return h, z_global


class MSTMHead(nn.Module):
    def __init__(self, d_model, spatial_vocab_size, temporal_vocab_size):
        super().__init__()
        self.s_pred = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, spatial_vocab_size),
        )
        self.t_pred = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, temporal_vocab_size),
        )

    def forward(self, h):
        return self.s_pred(h), self.t_pred(h)


class SemanticDecoder(nn.Module):
    def __init__(self, d_model=D_MODEL, poi_dim=POI_DIM):
        super().__init__()
        self.poi_dim = poi_dim
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.BatchNorm1d(d_model // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, poi_dim * 2),
        )

    def forward(self, z_global):
        out = self.decoder(z_global)
        pred_o = F.softmax(out[:, : self.poi_dim], dim=-1)
        pred_d = F.softmax(out[:, self.poi_dim :], dim=-1)
        return pred_o, pred_d


class ContrastiveClusterLayer(nn.Module):
    def __init__(self, n_clusters, d_model=D_MODEL, alpha=1.0):
        super().__init__()
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.cluster_centers = nn.Parameter(torch.empty(n_clusters, d_model))
        nn.init.xavier_normal_(self.cluster_centers.data)

    def forward(self, z):
        dist = torch.sum((z.unsqueeze(1) - self.cluster_centers) ** 2, dim=2)
        q = 1.0 / (1.0 + (dist / self.alpha))
        q = q ** ((self.alpha + 1.0) / 2.0)
        return q / torch.sum(q, dim=1, keepdim=True).clamp(min=1e-9)


# Keep old simstate import names while using the Wuhan-real implementation.
SimStateEncoder = STTraj2Vec
ClusterLayer = ContrastiveClusterLayer
