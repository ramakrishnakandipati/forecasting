"""Global N-HiTS and compact Temporal Fusion Transformer over booking curves.

One sample is a (property, segment, stay_date) curve ordered from lead 90 to lead 0.
Positions after the cutoff are masked, so one model forecasts the remaining
trajectory from any cutoff in a single forward pass. The network predicts the
residual (in scaled rooms) around the comparable additive pickup, at q10/q50/q90.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from src.config import QUANTILES
from src.features.pace_features import comp_dates
from src.utils.gpu_utils import amp_dtype, autocast, get_device, precision_name
from src.utils.logger import get_logger, log_event

log = get_logger("deep")
N_Q = len(QUANTILES)


def build_batch(frame, s, d, t, scale: np.ndarray) -> dict:
    """Tensors for samples (s, d, cutoff t). Sequence position j = max_lead - lead."""
    panel = frame.panel
    s, d, t = np.asarray(s), np.asarray(d), np.asarray(t)
    n, length = len(s), panel.otb.shape[2]
    p = panel.prop_of(s)
    sc = scale[s][:, None]
    cut = length - 1 - t
    position = np.arange(length)[None, :]
    mask = (position <= cut[:, None]).astype(np.float32)
    observed = panel.otb[s, d][:, ::-1]
    comp = frame.comp_curve(s, d, t)[:, ::-1]
    now = observed[np.arange(n), cut][:, None]
    comp_delta = (comp - comp[np.arange(n), cut][:, None]) / sc
    comps = comp_dates(d, t, frame.n_history)
    comp_bar = panel.bar[p[:, None], comps].mean(axis=1)[:, ::-1]
    bar_rel = (panel.bar[p, d][:, ::-1] / comp_bar - 1.0) * mask
    seq = np.stack([observed / sc * mask, mask, comp_delta * (1 - mask), comp / sc, bar_rel,
                    (observed - comp) / sc * mask], axis=-1)

    dates = panel.dates[d]
    dow = (dates.astype("int64") + 3) % 7
    angle = 2 * np.pi * (dates - dates.astype("datetime64[Y]")).astype(int) / 365.25
    static = np.column_stack([
        np.eye(len(panel.properties))[p], np.eye(len(panel.segments))[panel.seg_of(s)], np.eye(7)[dow],
        np.sin(angle), np.cos(angle), panel.event[p, d], t / (length - 1), now[:, 0] / sc[:, 0],
    ])
    return {
        "seq": torch.from_numpy(np.ascontiguousarray(seq, dtype=np.float32)),
        "static": torch.from_numpy(np.ascontiguousarray(static, dtype=np.float32)),
        "base": torch.from_numpy(np.ascontiguousarray(now / sc + comp_delta, dtype=np.float32)),
        "future": torch.from_numpy(np.ascontiguousarray(1 - mask, dtype=np.float32)),
    }


class NHiTSBlock(nn.Module):
    """Multi-rate sampling (max-pool) in, low-resolution knots out, interpolated to full length."""

    def __init__(self, length, channels, static_dim, hidden, pool, knots, dropout):
        super().__init__()
        self.pool, self.knots, self.length = pool, knots, length
        pooled = (length + pool - 1) // pool
        self.mlp = nn.Sequential(
            nn.Linear(pooled * channels + static_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU())
        self.theta_back = nn.Linear(hidden, pooled)
        self.theta_fore = nn.Linear(hidden, knots * N_Q)

    def forward(self, residual, others, static):
        x = torch.cat([residual.unsqueeze(1), others], dim=1)
        x = F.max_pool1d(x, self.pool, ceil_mode=True)
        h = self.mlp(torch.cat([x.flatten(1), static], dim=1))
        back = F.interpolate(self.theta_back(h).unsqueeze(1).float(), size=self.length, mode="linear",
                             align_corners=False).squeeze(1)
        fore = self.theta_fore(h).view(-1, N_Q, self.knots).float()
        fore = F.interpolate(fore, size=self.length, mode="linear", align_corners=False)
        return back, fore


class NHiTS(nn.Module):
    def __init__(self, length, channels, static_dim, cfg):
        super().__init__()
        self.blocks = nn.ModuleList(
            NHiTSBlock(length, channels, static_dim, cfg["hidden"], pool, knots, cfg["dropout"])
            for pool, knots in ((8, 12), (4, 24), (1, length)))

    def forward(self, seq, static):
        x = seq.transpose(1, 2)
        residual, others = x[:, 0], x[:, 1:]
        total = 0
        for block in self.blocks:
            back, fore = block(residual, others, static)
            residual = (residual - back) * seq[:, :, 1]
            total = total + fore
        return total.transpose(1, 2)  # [B, L, Q]


class GRN(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, dim), nn.Linear(dim, dim * 2)
        self.drop, self.norm = nn.Dropout(dropout), nn.LayerNorm(dim)

    def forward(self, x):
        h = self.drop(self.fc2(F.elu(self.fc1(x))))
        return self.norm(x + F.glu(h, dim=-1))


class CompactTFT(nn.Module):
    """Variable selection, static-initialised LSTM, causal self-attention and quantile head."""

    def __init__(self, length, channels, static_dim, cfg):
        super().__init__()
        dim = cfg["tft_hidden"]
        n_vars = channels + 1  # sequence channels + position
        self.embed = nn.Parameter(torch.randn(n_vars, dim) * 0.1)
        self.bias = nn.Parameter(torch.zeros(n_vars, dim))
        self.static = nn.Sequential(nn.Linear(static_dim, dim), nn.ELU(), nn.Linear(dim, dim))
        self.select = nn.Sequential(nn.Linear(n_vars + dim, dim), nn.ELU(), nn.Linear(dim, n_vars))
        self.init_h, self.init_c = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.lstm = nn.LSTM(dim, dim, batch_first=True)
        self.enrich = GRN(dim, cfg["dropout"])
        self.attn = nn.MultiheadAttention(dim, cfg["tft_heads"], dropout=cfg["dropout"], batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.out_grn = GRN(dim, cfg["dropout"])
        self.head = nn.Linear(dim, N_Q)
        self.register_buffer("position", torch.linspace(0, 1, length))
        self.register_buffer("causal", torch.triu(torch.ones(length, length, dtype=torch.bool), 1))

    def forward(self, seq, static):
        b, length, _ = seq.shape
        values = torch.cat([seq, self.position.expand(b, length).unsqueeze(-1)], dim=-1)
        context = self.static(static)
        expanded = context.unsqueeze(1).expand(-1, length, -1)
        weights = self.select(torch.cat([values, expanded], dim=-1)).softmax(-1)
        x = ((weights * values).unsqueeze(-1) * self.embed + weights.unsqueeze(-1) * self.bias).sum(2)
        state = (self.init_h(context).unsqueeze(0).contiguous(), self.init_c(context).unsqueeze(0).contiguous())
        state = tuple(v.to(x.dtype) for v in state)
        hidden, _ = self.lstm(x + context.unsqueeze(1), state)
        hidden = self.enrich(hidden + context.unsqueeze(1))
        attended, _ = self.attn(hidden, hidden, hidden, attn_mask=self.causal, need_weights=False)
        return self.head(self.out_grn(self.norm(hidden + attended)))


MODEL_CLASSES = {"nhits": NHiTS, "tft": CompactTFT}


def pinball(pred, target, weight):
    q = pred.new_tensor(QUANTILES)
    err = target.unsqueeze(-1) - pred
    loss = torch.maximum(q * err, (q - 1) * err).mean(-1)
    return (loss * weight).sum() / weight.sum().clamp(min=1)


class DeepForecaster:
    def __init__(self, kind: str, cfg: dict, scale: np.ndarray, dims: tuple):
        self.kind, self.cfg, self.scale, self.dims = kind, cfg, scale, dims
        self.device = get_device()
        self.net = MODEL_CLASSES[kind](*dims, cfg).to(self.device)

    @classmethod
    def fit(cls, kind, cfg, frame, train_idx, seed=0, tag="final"):
        """Train on stay dates `train_idx` with several random cutoffs per curve."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        panel = frame.panel
        n_s, length = panel.n_series, panel.otb.shape[2]
        scale = np.maximum(frame.otb_star[:, train_idx, 0].mean(axis=1), 1.0)
        s = np.repeat(np.arange(n_s), len(train_idx))
        d = np.tile(train_idx, n_s)

        n_views = 10  # random cutoff sets, cycled across epochs; targets are unconstrained demand
        views = []
        for _ in range(n_views):
            t = rng.integers(1, length, len(s))
            focus = rng.random(len(s)) < 0.25
            t[focus] = rng.choice([90, 60, 30, 14, 7], focus.sum())
            batch = build_batch(frame, s, d, t, scale)
            target = frame.otb_star[s, d][:, ::-1] / scale[s][:, None]
            batch["target"] = torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32))
            views.append(batch)
        probe = views[0]
        model = cls(kind, cfg, scale, (length, probe["seq"].shape[-1], probe["static"].shape[-1]))
        device = model.device
        data = {k: torch.cat([v[k] for v in views]).to(device) for k in probe}

        loader = DataLoader(torch.arange(len(s)), batch_size=cfg["batch_size"], shuffle=True,
                            pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(seed))
        opt = torch.optim.AdamW(model.net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=cfg["epochs"] * len(loader))
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype() == torch.float16)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        model.net.train()
        for epoch in range(cfg["epochs"]):
            total = torch.zeros((), device=device)
            offset = (epoch % n_views) * len(s)
            for idx in loader:
                i = idx.to(device, non_blocking=True) + offset
                with autocast():
                    out = model.net(data["seq"][i], data["static"][i])
                out = out.float() + data["base"][i].unsqueeze(-1)
                loss = pinball(out, data["target"][i], data["future"][i])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.detach()
            if epoch % 10 == 0 or epoch == cfg["epochs"] - 1:
                value = total.item() / len(loader)
                log_event("training_metrics.jsonl", "deep_epoch", model=kind, tag=tag, epoch=epoch,
                          pinball_loss=value, device=device.type, precision=precision_name())
                log.info("%s[%s] epoch %d pinball=%.4f", kind, tag, epoch, value)
        peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        log_event("training_metrics.jsonl", "model_trained", model=kind, tag=tag, device=device.type,
                  seconds=round(time.time() - start, 2), samples=len(s), peak_vram_gb=round(peak, 3),
                  parameters=sum(p.numel() for p in model.net.parameters()))
        model.net.eval()
        return model

    @torch.no_grad()
    def predict(self, frame, s, d, t, chunk: int = 1024) -> np.ndarray:
        """Rooms trajectory [n, L, Q] indexed by lead."""
        s, d, t = np.asarray(s), np.asarray(d), np.asarray(t)
        self.net.eval()
        outputs = []
        for a in range(0, len(s), chunk):
            sl = slice(a, a + chunk)
            batch = build_batch(frame, s[sl], d[sl], t[sl], self.scale)
            with autocast():
                out = self.net(batch["seq"].to(self.device), batch["static"].to(self.device))
            out = (out.float() + batch["base"].to(self.device).unsqueeze(-1)).sort(dim=-1).values
            outputs.append(out.cpu().numpy())
        scaled = np.concatenate(outputs) * self.scale[s][:, None, None]
        traj = np.maximum(scaled[:, ::-1, :], 0.0)  # back to lead indexing
        observed = frame.panel.otb[s, d]
        leads = np.arange(observed.shape[1])[None, :]
        return np.where((leads < t[:, None])[..., None], traj, observed[..., None]).astype(np.float32)

    def save(self, path):
        torch.save({"kind": self.kind, "cfg": self.cfg, "dims": list(self.dims),
                    "scale": torch.from_numpy(np.asarray(self.scale)),
                    "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, map_location=get_device(), weights_only=True)
        model = cls(ckpt["kind"], ckpt["cfg"], ckpt["scale"].cpu().numpy(), tuple(ckpt["dims"]))
        model.net.load_state_dict(ckpt["state_dict"])
        model.net.eval()
        return model
