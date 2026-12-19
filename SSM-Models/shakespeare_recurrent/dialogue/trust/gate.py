"""Post-retrieval trust from causal predictive distributions only."""

import torch

FEATURES = (
    "b_peak",
    "b_entropy",
    "p_peak",
    "p_entropy",
    "e_peak",
    "e_entropy",
    "copy_tv",
    "edit_tv",
)
KINDS = {"temperature": 0, "static": 0, "confidence": 2, "evidence": 8}


def features(b, p, e):
    b0, p0, e0 = b.exp(), p.exp(), e.exp()
    return torch.stack(
        (
            b0.amax(-1),
            -(b * b0).sum(-1),
            p0.amax(-1),
            -(p * p0).sum(-1),
            e0.amax(-1),
            -(e * e0).sum(-1),
            (p0 - b0).abs().sum(-1) * 0.5,
            (e0 - p0).abs().sum(-1) * 0.5,
        ),
        -1,
    )


def coefficients(f, w):
    """Weights are folded to an intercept and eight raw feature slopes."""
    return 2 * torch.sigmoid(f @ w[:, 1:].T + w[:, 0])


def mix(b, p, e, abc):
    a, g, h = abc.unbind(-1)
    return b * a[..., None] + (p - b) * g[..., None] + (e - p) * h[..., None]


def predict(b, p, e, w):
    return mix(b, p, e, coefficients(features(b, p, e), w)).log_softmax(-1)


def fit(b, p, e, f, y, miss, kind, extra):
    # Optimize a small number of full-batch parameters. Regularize slopes in
    # standardized coordinates. All three coefficients equal one at zero.
    dim = KINDS[kind]
    mean = f.mean(0)
    std = f.std(0).clamp_min(0.01)
    x = ((f - mean) / std)[:, :dim].contiguous()
    v = b.new_zeros(1 if kind == "temperature" else 3, dim + 1, requires_grad=True)
    weights = 1 + extra * miss.float()
    weights = weights / weights.mean()
    opt = torch.optim.LBFGS(
        [v], lr=1.0, max_iter=36, line_search_fn="strong_wolfe", tolerance_change=1e-8
    )

    def closure():
        opt.zero_grad(set_to_none=True)
        # The shared inverse temperature remains constant across contexts.
        if kind == "temperature":
            abc = (2 * v.sigmoid()).expand(len(b), 3)
        else:
            offset = v[:, 0].expand(len(b), 3)
            if dim:
                shift = x @ v[1:, 1:].T
                offset = offset + torch.nn.functional.pad(shift, (1, 0))
            abc = 2 * offset.sigmoid()
        loss = torch.nn.functional.cross_entropy(mix(b, p, e, abc), y, reduction="none")
        value = (
            (weights * loss).mean()
            + 0.00015 * v[:, 1:].square().sum()
            + 0.000003 * v[:, 0].square().sum()
        )
        value.backward()
        return value

    opt.step(closure)
    with torch.no_grad():
        w = b.new_zeros((3, len(FEATURES) + 1))
        w[:, 0] = v[:, 0]
        if dim:
            w[1:, 1 : dim + 1] = v[1:, 1:] / std[:dim]
            w[:, 0] -= w[:, 1:] @ mean
        if not w.isfinite().all():
            raise ArithmeticError("nonfinite gate")
        return w
