"""The compact cell adapter of the C family (design section 6): retained cells -> a latent on a sphere of FIXED radius -> separate decoders
scored against FIXED targets.

  input    Q = 64 unit DINO.txt-aligned cell vectors u_q (1,024), their image positions pos_q in [0, 1]^2 (row, column), validity ok_q, and
           the photograph's 42-dim relation profile r. No coordinates, campaign or provider ever enter.
  token    content Linear(1024, d_tok); position Fourier features (n_freq per axis, sin / cos) Linear(4 n_freq, d_tok); NONLINEAR fusion
           GELU-MLP(2 d_tok -> 2 d_tok -> d_tok) + LayerNorm per cell token (an additive content + position embedding erases arrangement);
           one relation token Linear(42, d_tok) + a learned type vector
  encoder  `layers` pre-norm transformer layers (d_tok, `heads`, ff, no dropout, padding mask), attention pooling by `slots` learned
           queries, Linear(slots d_tok, d_lat), then normalize x sqrt(d_lat): the latent's NORM IS FIXED (structural, not a penalty)
  decoders bands g_b(e) (4 x 1,024), image g_i(e) (1,024), relations g_r(e) (42), arrangement g_c(e, pos) -> unit 1,024 vector at a queried
           image position (no cell bypass); losses: squared Euclidean distance for bands / image / relations, 1 - cosine for cells; each
           divided by the loss of the fit-row mean predictor (fit-only constants) so L_rec is a sum of fractions of trivial baselines."""
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

REL_DIM = 42
torch.backends.mha.set_fastpath_enabled(False)   # one attention path in training and evaluation: the eval-only fast path differs by ~2e-7 and would break exact
                                                 # equalities (a frozen joint adapter must reproduce the frozen arm bit for bit; tested)


def fourier(pos, n_freq):
    """(..., 2) positions in [0, 1] -> (..., 4 n_freq) sin / cos features at frequencies 2^k pi, k < n_freq."""
    f = (2.0 ** torch.arange(n_freq, device=pos.device, dtype=pos.dtype)) * math.pi; a = pos[..., None] * f
    return torch.cat([torch.sin(a), torch.cos(a)], -1).flatten(-2)


def mlp(d_in, d_hidden, d_out): return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


class CellAdapter(nn.Module):
    def __init__(self, d_tok=128, heads=4, layers=2, ff=256, slots=4, d_lat=256, n_freq=8, D=1024, rel_dim=REL_DIM):
        super().__init__(); self.d_lat, self.n_freq = int(d_lat), int(n_freq)
        self.content = nn.Linear(D, d_tok); self.posproj = nn.Linear(4 * n_freq, d_tok); self.fuse = mlp(2 * d_tok, 2 * d_tok, d_tok); self.norm = nn.LayerNorm(d_tok)
        self.rel = nn.Linear(rel_dim, d_tok); self.rel_type = nn.Parameter(torch.zeros(d_tok))
        layer = nn.TransformerEncoderLayer(d_tok, heads, ff, dropout=0.0, batch_first=True, norm_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); self.queries = nn.Parameter(torch.randn(slots, d_tok) * 0.02)
        self.pool = nn.MultiheadAttention(d_tok, heads, dropout=0.0, batch_first=True); self.out = nn.Linear(slots * d_tok, d_lat)

    def forward(self, u, pos, ok, rel):
        """u (B, Q, D) unit vectors (zeros where invalid), pos (B, Q, 2), ok (B, Q) bool, rel (B, 42) -> e (B, d_lat) with |e| = sqrt(d_lat)."""
        tok = self.norm(self.fuse(torch.cat([self.content(u), self.posproj(fourier(pos, self.n_freq))], -1)))
        seq = torch.cat([(self.rel(rel) + self.rel_type)[:, None], tok], 1); pad = torch.cat([torch.zeros_like(ok[:, :1]), ~ok], 1)
        h = self.encoder(seq, src_key_padding_mask=pad); q = self.queries[None].expand(len(u), -1, -1); z, _ = self.pool(q, h, h, key_padding_mask=pad, need_weights=False)
        return F.normalize(self.out(z.flatten(1)), dim=-1) * math.sqrt(self.d_lat)


class Decoders(nn.Module):
    def __init__(self, d_lat=256, D=1024, hidden=512, n_freq=8, rel_dim=REL_DIM):
        super().__init__(); self.n_freq = int(n_freq)
        self.bands = mlp(d_lat, hidden, 4 * D); self.img = mlp(d_lat, hidden, D); self.rel = mlp(d_lat, 128, rel_dim); self.cell = mlp(d_lat + 4 * n_freq, hidden, D)

    def cells(self, e, pos):
        """Unit vectors at queried positions: e (B, d), pos (B, Q, 2) -> (B, Q, D)."""
        x = torch.cat([e[:, None].expand(-1, pos.shape[1], -1), fourier(pos, self.n_freq)], -1); return F.normalize(self.cell(x), dim=-1)


class AdapterModel(nn.Module):
    """Encoder + decoders (the pretraining / reconstruction model; the field holds the encoder as `adapter` in the joint arm)."""
    def __init__(self, cfg):
        super().__init__(); a = dict(cfg); D = int(a.get('D', 1024)); rd = int(a.get('rel_dim', REL_DIM))
        self.enc = CellAdapter(a['d_tok'], a['heads'], a['layers'], a['ff'], a['slots'], a['d_lat'], a['n_freq'], D, rd); self.dec = Decoders(a['d_lat'], D, a['dec_hidden'], a['n_freq'], rd)


def rec_terms(dec, e, y_bands, y_img, rel, u, pos, ok):
    """Per-term mean reconstruction losses (bands / image / relations: squared Euclidean distance per row; cells: 1 - cosine over valid cells)."""
    lb = ((dec.bands(e) - y_bands) ** 2).sum(-1).mean(); li = ((dec.img(e) - y_img) ** 2).sum(-1).mean(); lr = ((dec.rel(e) - rel) ** 2).sum(-1).mean()
    c = dec.cells(e, pos); okf = ok.float(); lc = ((1 - (c * u).sum(-1)) * okf).sum() / okf.sum().clamp(min=1)
    return dict(bands=lb, image=li, rel=lr, cells=lc)


def cells_baseline(chunks):
    """The cell term's constant baseline from (u (n, Q, D), ok (n, Q)) chunks, accumulated in float64: the fit-row mean unit direction ubar
    (validity-weighted, normalised) and the mean 1 - <u, ubar> over valid cells. Two passes, so memory stays one chunk."""
    chunks = list(chunks) if not callable(chunks) else chunks
    it = chunks if not callable(chunks) else chunks(); acc = None
    for u, ok in it:
        okf = np.asarray(ok, np.float64); v = np.einsum('nqd,nq->d', np.asarray(u, np.float64), okf); acc = v if acc is None else acc + v
    ubar = acc / max(np.linalg.norm(acc), 1e-12); num = den = 0.0
    it = chunks if not callable(chunks) else chunks()
    for u, ok in it:
        okf = np.asarray(ok, np.float64); num += float(((1 - np.asarray(u, np.float64) @ ubar) * okf).sum()); den += float(okf.sum())
    return num / max(den, 1)


def baselines(y_bands, y_img, rel, u, ok, cells=None):
    """Fit-only constants: the loss of the fit-row mean predictor for every term (from a seeded fit subsample). cells: the cell baseline
    when computed chunk-wise by the caller (cells_baseline); otherwise from u, ok in memory."""
    yb = np.asarray(y_bands, np.float64); yi = np.asarray(y_img, np.float64); rr = np.asarray(rel, np.float64)
    return dict(bands=float(((yb - yb.mean(0)) ** 2).sum(-1).mean()), image=float(((yi - yi.mean(0)) ** 2).sum(-1).mean()), rel=float(((rr - rr.mean(0)) ** 2).sum(-1).mean()),
                cells=float(cells if cells is not None else cells_baseline([(u, ok)])))


def rec_loss(terms, base, min_base=1e-12):
    """L_rec = sum_t L_t / L0_t (a sum of fractions of the trivial baselines) and the per-term fractions for logging. A term whose baseline
    is not positive (a constant target: nothing to reconstruct) is excluded, never divided by zero; an all-excluded call fails closed."""
    fr = {k: v / base[k] for k, v in terms.items() if base.get(k, 0.0) > min_base}
    if not fr: raise ValueError('every reconstruction baseline is zero: no term to fit')
    return sum(fr.values()), {k: float(v.detach()) for k, v in fr.items()}


@torch.no_grad()
def relative_spread(E):
    """RMS distance of latents to their centroid divided by their RMS norm: on a sphere of fixed radius, collapse (every latent pointing the
    same way) drives it to 0 whatever the rank of the residual noise; 1 for well-spread directions."""
    X = E.double(); return float(((X - X.mean(0, keepdim=True)) ** 2).sum(1).mean().sqrt() / (X ** 2).sum(1).mean().sqrt().clamp(min=1e-300))


@torch.no_grad()
def effective_rank(E):
    """exp(entropy of the normalised squared singular values) of a (n, d) latent matrix (centred): 1 when the variation is one-dimensional,
    d when it is isotropic. Scale-free: it does NOT detect collapse by itself (tiny isotropic noise around one direction has full rank); read it
    with relative_spread."""
    X = E - E.mean(0, keepdim=True); s = torch.linalg.svdvals(X.double()); p = s ** 2 / (s ** 2).sum().clamp(min=1e-300); p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))
