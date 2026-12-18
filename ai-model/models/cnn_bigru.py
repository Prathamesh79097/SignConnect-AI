import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import MODEL_FEATURE_COUNT, compute_model_features


class ResidualConv1DBlock(nn.Module):
    """Residual 1D temporal convolution block with BatchNorm, GELU, and Dropout."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dropout: float = 0.15):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + residual)


class TemporalAttentionPool(nn.Module):
    """Learned attention pooling over temporal Bi-GRU hidden states."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        scores = self.attn(x)  # (B, T, 1)
        weights = torch.softmax(scores, dim=1)
        return torch.sum(x * weights, dim=1)


class CosineClassifier(nn.Module):
    """Cosine similarity classifier with learnable temperature for large-vocabulary ASL."""

    def __init__(self, in_features: int, num_classes: int, init_scale: float = 20.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.scale = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        return self.scale.clamp(min=1.0, max=64.0) * F.linear(x_norm, w_norm)


class ASLCNNBiGRU(nn.Module):
    """
    Hybrid 1D-CNN + Bi-GRU model for ASL sign recognition from normalized hand & pose sequences.
    Accepts raw normalized sequences (B, T, 162) and expands them on-the-fly to 447 channels
    (positions, visibility, masked motion velocities, and wrist-relative hand shapes).
    """

    def __init__(
        self,
        num_classes: int,
        raw_input_features: int = 162,
        cnn_channels: tuple[int, int, int] = (256, 384, 384),
        gru_hidden: int = 256,
        gru_layers: int = 2,
        dropout: float = 0.30,
        use_cosine_classifier: bool = True,
    ):
        super().__init__()
        self.raw_input_features = raw_input_features
        self.num_classes = num_classes
        self.use_cosine_classifier = use_cosine_classifier

        c1, c2, c3 = cnn_channels
        self.input_norm = nn.LayerNorm(MODEL_FEATURE_COUNT)
        self.input_proj = nn.Sequential(
            nn.Conv1d(MODEL_FEATURE_COUNT, c1, kernel_size=1, bias=False),
            nn.BatchNorm1d(c1),
            nn.GELU(),
            nn.Dropout(0.10),
        )

        self.cnn = nn.Sequential(
            ResidualConv1DBlock(c1, c1, kernel_size=3, dropout=0.15),
            ResidualConv1DBlock(c1, c2, kernel_size=5, dropout=0.15),
            nn.MaxPool1d(kernel_size=2),
            ResidualConv1DBlock(c2, c3, kernel_size=3, dropout=0.20),
        )

        self.bigru = nn.GRU(
            input_size=c3,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.25 if gru_layers > 1 else 0.0,
        )
        gru_out_dim = gru_hidden * 2
        self.gru_norm = nn.LayerNorm(gru_out_dim)

        self.attn_pool = TemporalAttentionPool(gru_out_dim)
        self.head = nn.Sequential(
            nn.Linear(gru_out_dim * 2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if use_cosine_classifier:
            self.classifier = CosineClassifier(512, num_classes)
        else:
            self.classifier = nn.Linear(512, num_classes)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        # x_raw: (B, T, 162) -> expanded to (B, T, 447)
        x = compute_model_features(x_raw)
        x = self.input_norm(x)

        # Conv1d expects (B, C, T)
        x = x.transpose(1, 2)
        x = self.input_proj(x)
        x = self.cnn(x)
        x = x.transpose(1, 2)  # (B, T/2, c3)

        # Keep GRU in float32 if needed? PyTorch AMP handles GRU in fp16 cleanly on Ampere (RTX 3050)
        gru_out, _ = self.bigru(x)
        gru_out = self.gru_norm(gru_out)

        attn_feat = self.attn_pool(gru_out)
        mean_feat = torch.mean(gru_out, dim=1)
        pooled = torch.cat([attn_feat, mean_feat], dim=-1)

        emb = self.head(pooled)
        return self.classifier(emb)


_STATIC_HAND_PARENTS = (0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19)


def augment_hand_batch(x: torch.Tensor, flip_prob: float = 0.5, noise_std: float = 0.015) -> torch.Tensor:
    """Apply GPU-vectorized flip, small 2D rotation, scale, and jitter to (B, 21, 3)."""
    b = x.size(0)
    device = x.device
    out = x.clone()
    if flip_prob > 0:
        flip_mask = torch.rand(b, device=device) < flip_prob
        out[flip_mask, :, 0] = -out[flip_mask, :, 0]
    angles = (torch.rand(b, device=device) * 2.0 - 1.0) * (15.0 * 3.14159265 / 180.0)
    cos_a = torch.cos(angles).view(b, 1)
    sin_a = torch.sin(angles).view(b, 1)
    xc, yc = out[:, :, 0], out[:, :, 1]
    out[:, :, 0] = xc * cos_a - yc * sin_a
    out[:, :, 1] = xc * sin_a + yc * cos_a
    out = out * torch.empty((b, 1, 1), device=device).uniform_(0.90, 1.10)
    if noise_std > 0:
        out = out + torch.randn_like(out) * noise_std
    return out


class ASLStaticCNNBiGRU(nn.Module):
    """Lightweight 1D-CNN + Bi-GRU over 21 wrist-normalized hand landmarks (0-9 and A-Z)."""

    def __init__(self, num_classes: int = 36):
        super().__init__()
        self.register_buffer("parents", torch.tensor(_STATIC_HAND_PARENTS, dtype=torch.long), persistent=False)
        self.cnn = nn.Sequential(
            nn.Conv1d(6, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.bigru = nn.GRU(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.20,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        bones = pts - pts[:, self.parents, :]
        x = torch.cat([pts, bones], dim=-1)
        x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        gru_out, _ = self.bigru(x)
        return self.classifier(torch.mean(gru_out, dim=1))
