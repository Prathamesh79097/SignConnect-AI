import numpy as np
import torch

# Upper-body MediaPipe Pose landmark indices:
# 0: nose, 2: left_eye, 5: right_eye, 9: mouth_left, 10: mouth_right,
# 11: left_shoulder, 12: right_shoulder, 13: left_elbow, 14: right_elbow,
# 15: left_wrist, 16: right_wrist
POSE_INDICES = (0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16)
NUM_HAND_LANDMARKS = 21
NUM_POSE_LANDMARKS = len(POSE_INDICES)

LEFT_HAND_DIM = NUM_HAND_LANDMARKS * 3    # 63 -> [0:63]
RIGHT_HAND_DIM = NUM_HAND_LANDMARKS * 3   # 63 -> [63:126]
POSE_DIM = NUM_POSE_LANDMARKS * 3         # 33 -> [126:159]
VIS_DIM = 3                               # [159:162]: left_vis, right_vis, pose_vis

RAW_FEATURE_COUNT = LEFT_HAND_DIM + RIGHT_HAND_DIM + POSE_DIM + VIS_DIM  # 162
MODEL_FEATURE_COUNT = RAW_FEATURE_COUNT + (LEFT_HAND_DIM + RIGHT_HAND_DIM + POSE_DIM) + (LEFT_HAND_DIM + RIGHT_HAND_DIM)  # 447

TARGET_FRAMES = 48
FEATURE_LAYOUT = "norm_left_xyz_63,norm_right_xyz_63,norm_upper_pose_xyz_33,vis_3"

# Within POSE_INDICES: indices 5 and 6 correspond to pose landmarks 11 and 12 (shoulders)
_LEFT_SHOULDER_IDX = 5
_RIGHT_SHOULDER_IDX = 6

# Pairs within POSE_INDICES to swap when horizontally mirroring
_POSE_SWAP_PAIRS = (
    (1, 2),   # eyes (2, 5)
    (3, 4),   # mouth (9, 10)
    (5, 6),   # shoulders (11, 12)
    (7, 8),   # elbows (13, 14)
    (9, 10),  # wrists (15, 16)
)


def normalize_frame_landmarks(
    left_xyz: np.ndarray | None,
    right_xyz: np.ndarray | None,
    pose_xyz: np.ndarray | None,
) -> np.ndarray:
    """Normalize hand and upper-body pose coordinates into a shoulder-centered frame."""
    out = np.zeros(RAW_FEATURE_COUNT, dtype=np.float32)

    if pose_xyz is not None:
        ls = pose_xyz[_LEFT_SHOULDER_IDX]
        rs = pose_xyz[_RIGHT_SHOULDER_IDX]
        cx = 0.5 * (ls[0] + rs[0])
        cy = 0.5 * (ls[1] + rs[1])
        cz = 0.5 * (ls[2] + rs[2])
        scale = float(np.hypot(ls[0] - rs[0], ls[1] - rs[1]))
        scale = float(np.clip(scale, 0.08, 1.0))

        pose_norm = (pose_xyz - np.array([cx, cy, cz], dtype=np.float32)) / scale
        pose_norm = np.clip(pose_norm, -5.0, 5.0)
        out[126:159] = pose_norm.reshape(-1)
        out[161] = 1.0
    else:
        cx, cy, cz = 0.5, 0.5, 0.0
        scale = 0.25

    center = np.array([cx, cy, cz], dtype=np.float32)

    if left_xyz is not None:
        left_norm = np.clip((left_xyz - center) / scale, -5.0, 5.0)
        out[0:63] = left_norm.reshape(-1)
        out[159] = 1.0

    if right_xyz is not None:
        right_norm = np.clip((right_xyz - center) / scale, -5.0, 5.0)
        out[63:126] = right_norm.reshape(-1)
        out[160] = 1.0

    return out


def resample_sequence(
    sequence: np.ndarray,
    target_frames: int = TARGET_FRAMES,
    temporal_margin_ratio: float = 0.10,
) -> np.ndarray:
    """Trim leading/trailing non-hand frames (with margin) and linearly resample to target_frames."""
    seq = np.asarray(sequence, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[1] != RAW_FEATURE_COUNT:
        raise ValueError(f"Expected shape (T, {RAW_FEATURE_COUNT}), got {seq.shape}")

    hand_visible = (seq[:, 159] > 0.5) | (seq[:, 160] > 0.5)
    detected = np.flatnonzero(hand_visible)

    if len(detected) > 0:
        first = int(detected[0])
        last = int(detected[-1])
        margin = int(np.ceil((last - first + 1) * temporal_margin_ratio))
        start = max(0, first - margin)
        end = min(len(seq), last + margin + 1)
        seq = seq[start:end]
    else:
        # Fallback to pose-visible frames if hands were not detected
        pose_visible = seq[:, 161] > 0.5
        if not np.any(pose_visible):
            raise RuntimeError("Neither hands nor pose detected")

    if len(seq) == 1:
        return np.repeat(seq, target_frames, axis=0)

    old_pos = np.linspace(0.0, len(seq) - 1, len(seq), dtype=np.float32)
    new_pos = np.linspace(0.0, len(seq) - 1, target_frames, dtype=np.float32)

    out = np.empty((target_frames, RAW_FEATURE_COUNT), dtype=np.float32)
    for col in range(159):
        out[:, col] = np.interp(new_pos, old_pos, seq[:, col])

    # Nearest-neighbor for binary visibility flags
    nearest_idx = np.rint(new_pos).astype(np.int64)
    out[:, 159:162] = seq[nearest_idx, 159:162]
    return out


def augment_sequence_batch(
    x: torch.Tensor,
    flip_prob: float = 0.5,
    noise_std: float = 0.015,
    scale_range: tuple[float, float] = (0.90, 1.10),
    shift_std: float = 0.04,
) -> torch.Tensor:
    """Apply GPU-vectorized spatial/temporal augmentations to a batch (B, T, 162)."""
    b, t, _ = x.shape
    device = x.device
    out = x.clone()

    # 1. Horizontal mirror (flip x -> -x, swap left/right hands and pose pairs)
    if flip_prob > 0:
        flip_mask = torch.rand(b, device=device) < flip_prob
        if flip_mask.any():
            flipped = out[flip_mask]
            # Flip X coordinate of all 53 landmarks (every 3rd value starting at 0)
            flipped[:, :, 0:159:3] = -flipped[:, :, 0:159:3]

            # Swap left and right hands + visibility
            left_h = flipped[:, :, 0:63].clone()
            right_h = flipped[:, :, 63:126].clone()
            flipped[:, :, 0:63] = right_h
            flipped[:, :, 63:126] = left_h

            left_v = flipped[:, :, 159].clone()
            flipped[:, :, 159] = flipped[:, :, 160]
            flipped[:, :, 160] = left_v

            # Swap symmetric upper-body pose landmarks
            pose = flipped[:, :, 126:159].clone().view(-1, t, NUM_POSE_LANDMARKS, 3)
            for a, b_idx in _POSE_SWAP_PAIRS:
                tmp = pose[:, :, a, :].clone()
                pose[:, :, a, :] = pose[:, :, b_idx, :]
                pose[:, :, b_idx, :] = tmp
            flipped[:, :, 126:159] = pose.reshape(-1, t, POSE_DIM)
            out[flip_mask] = flipped

    # 2. Random spatial scale and translation on visible coordinates
    s_min, s_max = scale_range
    scale = torch.empty((b, 1, 1), device=device).uniform_(s_min, s_max)
    shift_xy = torch.randn((b, 1, 2), device=device) * shift_std

    coords = out[:, :, :159].view(b, t, 53, 3)
    vis_l = out[:, :, 159:160].unsqueeze(-1)  # (B, T, 1, 1)
    vis_r = out[:, :, 160:161].unsqueeze(-1)
    vis_p = out[:, :, 161:162].unsqueeze(-1)
    landmark_vis = torch.cat(
        [
            vis_l.expand(-1, -1, 21, -1),
            vis_r.expand(-1, -1, 21, -1),
            vis_p.expand(-1, -1, NUM_POSE_LANDMARKS, -1),
        ],
        dim=2,
    )

    coords = coords * scale.unsqueeze(-1)
    coords[:, :, :, :2] = coords[:, :, :, :2] + shift_xy.unsqueeze(2)
    if noise_std > 0:
        coords = coords + torch.randn_like(coords) * noise_std
    coords = coords * landmark_vis
    out[:, :, :159] = coords.reshape(b, t, 159)

    # 3. Random temporal frame masking (simulate brief occlusion/dropout)
    drop_mask = torch.rand((b, t, 1), device=device) < 0.05
    out[:, :, :159] = out[:, :, :159].masked_fill(drop_mask, 0.0)
    out[:, :, 159:162] = out[:, :, 159:162].masked_fill(drop_mask, 0.0)

    return out


def compute_model_features(x: torch.Tensor) -> torch.Tensor:
    """
    Expand raw normalized landmarks (B, T, 162) into 447 channels:
    - 162 normalized landmarks + visibility flags
    - 159 masked temporal velocities (frame-to-frame deltas)
    - 126 wrist-relative, hand-scale-normalized handshape coordinates
    """
    b, t, _ = x.shape
    coords = x[:, :, :159]
    vis_l = x[:, :, 159:160]
    vis_r = x[:, :, 160:161]
    vis_p = x[:, :, 161:162]

    # Per-coordinate visibility mask (B, T, 159)
    mask_l = vis_l.expand(-1, -1, 63)
    mask_r = vis_r.expand(-1, -1, 63)
    mask_p = vis_p.expand(-1, -1, 33)
    coord_mask = torch.cat([mask_l, mask_r, mask_p], dim=-1)

    # Masked temporal velocity: only valid when both t and t-1 are visible
    vel = torch.zeros_like(coords)
    both_vis = coord_mask[:, 1:, :] * coord_mask[:, :-1, :]
    vel[:, 1:, :] = (coords[:, 1:, :] - coords[:, :-1, :]) * both_vis

    # Wrist-relative hand shape (invariant to arm position in space)
    def _hand_shape(hand_flat: torch.Tensor, hand_vis: torch.Tensor) -> torch.Tensor:
        hand = hand_flat.view(b, t, 21, 3)
        wrist = hand[:, :, 0:1, :]
        rel = hand - wrist
        # Hand scale from wrist (0) to middle finger MCP (9)
        hand_scale = torch.linalg.norm(rel[:, :, 9, :2], dim=-1, keepdim=True).clamp(min=0.05)
        rel = (rel / hand_scale.unsqueeze(-1)).clamp(-4.0, 4.0)
        rel = rel * hand_vis.unsqueeze(-1)
        return rel.reshape(b, t, 63)

    left_shape = _hand_shape(x[:, :, 0:63], vis_l)
    right_shape = _hand_shape(x[:, :, 63:126], vis_r)

    return torch.cat([x, vel, left_shape, right_shape], dim=-1)
