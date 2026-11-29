"""Slide figures the paper does not have: the two knobs on Kodak 23, and the toy channel as a grid.

Writes, into figs/:
  intro_seen.png              the only pixels a fit sees: 4,096 on a jittered grid (1.6%), enlarged to 3 x 3
  knob_grid.png, knob_q.png   4,096 queries on a jittered grid, and from q_delta (Eq. 6 of the paper)
  knob_y.png, knob_T.png      the raw crop, and its rank transform from the 1,024 pilot labels (N/4)
  knob_T_curve.dat            T per color channel on [0, 1], for the curve drawn on the slide
  toy_<mu>_<target>.png       the channel Y = (S + mu) xi: samples, conditional mean, linear fit

The query family and the rank transform follow the paper's definitions (Eq. 6; the rank-transform
ablation, "the piecewise-linear empirical distribution function of the pilot labels"). They
illustrate the knobs; they are not the controller's selection for this image.

Run from this folder: python make_figs.py   (numpy, scipy, pillow, matplotlib)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.special import ndtr, ndtri

FIGS = Path(__file__).parent / "figs"
SIZE, N, PILOT, EPS = 512, 4096, 1024, 0.5
DELTA, V = 0.75, np.array([-0.82, -0.57])  # largest shift on the paper's grid; example direction
GREEN, ORANGE, BLUE, INK = "#009E73", "#E69F00", "#0072B2", "#1C1C1C"
rng = np.random.default_rng(202)


def crop(path: Path) -> np.ndarray:
    """Center 512 x 512 crop in [0, 1], the paper's preprocessing for Kodak."""
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255
    r0, c0 = (img.shape[0] - SIZE) // 2, (img.shape[1] - SIZE) // 2
    return img[r0 : r0 + SIZE, c0 : c0 + SIZE]


def jittered(n: int) -> np.ndarray:
    """Latents on a jittered n-cell grid in Phi-space; marginal law p0 = N(0, I)."""
    rows = max(r for r in range(1, int(n**0.5) + 1) if n % r == 0)
    cols = n // rows
    i, j = np.divmod(np.arange(n), cols)
    x = np.stack([(j + rng.random(n)) / cols, (i + rng.random(n)) / rows], axis=1)
    return ndtri(np.clip(x, 1e-12, 1 - 1e-12))


def draw_q(n: int) -> np.ndarray:
    """q_delta = eps p0 + (1 - eps) N(delta v, I): the floor on a grid, the rest shifted."""
    n_floor = round(EPS * n)
    return np.concatenate([jittered(n_floor), DELTA * V + rng.standard_normal((n - n_floor, 2))])


def save_dots(img: np.ndarray, u: np.ndarray, name: str, n_floor: int | None = None) -> None:
    """Queries over the paled image; with n_floor, the shifted share is green and v is an arrow."""
    x = ndtr(u) * SIZE  # x = Phi(u), first coordinate along columns
    k = len(x) if n_floor is None else n_floor
    fig = plt.figure(figsize=(3, 3), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(0.45 + 0.55 * img)  # paled so the dots read
    if n_floor is not None:  # q_delta / p0 above 1, as a green wash: where q puts extra queries
        u_pix = ndtri((np.indices((SIZE, SIZE))[::-1].reshape(2, -1).T + 0.5) / SIZE)
        ratio = (EPS + (1 - EPS) * np.exp(DELTA * u_pix @ V - DELTA**2 / 2)).reshape(SIZE, SIZE)
        wash = np.zeros((SIZE, SIZE, 4))
        wash[..., :3] = matplotlib.colors.to_rgb(GREEN)
        wash[..., 3] = 0.5 * np.clip((ratio - 1) / (ratio.max() - 1), 0, 1)
        ax.imshow(wash)
    ax.scatter(x[:k, 0], x[:k, 1], s=0.5, c=INK, linewidths=0)
    if n_floor is not None:
        ax.scatter(x[k:, 0], x[k:, 1], s=1.1, c=GREEN, linewidths=0)
        c, d = SIZE / 2, 0.3 * SIZE * V
        ax.annotate("", xy=(c + d[0], c + d[1]), xytext=(c, c),
                    arrowprops=dict(arrowstyle="-|>", lw=2.4, color="white", mutation_scale=18))
        ax.annotate("", xy=(c + d[0], c + d[1]), xytext=(c, c),
                    arrowprops=dict(arrowstyle="-|>", lw=1.3, color=INK, mutation_scale=14))
    ax.set_xlim(0, SIZE), ax.set_ylim(SIZE, 0), ax.axis("off")
    fig.savefig(FIGS / name), plt.close(fig)


def save_image(img: np.ndarray, name: str) -> None:
    Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8)).resize((660, 660)).save(FIGS / name)


def rank_transform(img: np.ndarray) -> np.ndarray:
    """Per channel, the piecewise-linear CDF of the pilot labels at 12 quantile knots; also writes the curves."""
    pix = img.reshape(-1, 3)
    u = jittered(PILOT)
    xy = np.minimum((ndtr(u) * SIZE).astype(int), SIZE - 1)
    labels = pix[xy[:, 1] * SIZE + xy[:, 0]]
    out = np.empty_like(pix)
    grid, curves = np.linspace(0, 1, 101), []
    for c in range(3):
        knots = np.quantile(labels[:, c], np.linspace(0, 1, 12)) + 1e-9 * np.arange(12)
        out[:, c] = np.interp(pix[:, c], knots, np.linspace(0, 1, 12))
        curves.append(np.interp(grid, knots, np.linspace(0, 1, 12)))
    np.savetxt(FIGS / "knob_T_curve.dat", np.column_stack([grid, *curves]), fmt="%.4f",
               header="y R G B", comments="")
    return out.reshape(img.shape)


def save_toy(mu: float, squared: bool, name: str, color: str) -> None:
    s, xi = rng.standard_normal(2500), rng.standard_normal(2500)
    y = (s + mu) * xi
    t = y**2 if squared else y
    grid = np.linspace(-2.7, 2.7, 200)
    mean = (grid + mu) ** 2 if squared else 0 * grid  # E[T(Y) | S]
    fit = (1 + mu**2) + 2 * mu * grid if squared else 0 * grid  # population least squares
    fig = plt.figure(figsize=(2.2, 1.5), dpi=220)
    ax = fig.add_axes([0.02, 0.04, 0.96, 0.92])
    ax.scatter(s, t, s=1.2, c="#B9BCC0", alpha=0.45, linewidths=0)
    ax.plot(grid, mean, c=color, lw=2.2)
    ax.plot(grid, fit, c=INK, lw=1.1, ls=(0, (4, 2)))
    ax.set_xlim(-2.7, 2.7), ax.set_ylim((-0.8, 11) if squared else (-5.5, 5.5))
    ax.set_xticks([]), ax.set_yticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9A9A96")
    fig.savefig(FIGS / name, transparent=True), plt.close(fig)


def save_seen(img: np.ndarray, u: np.ndarray, name: str) -> None:
    """The queried pixels in their colors on a light ground; each shown as a 3 x 3 block so it reads."""
    xy = np.minimum((ndtr(u) * SIZE).astype(int), SIZE - 1)
    out = np.full_like(img, 0.94)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            r, c = np.clip(xy[:, 1] + dr, 0, SIZE - 1), np.clip(xy[:, 0] + dc, 0, SIZE - 1)
            out[r, c] = img[xy[:, 1], xy[:, 0]]
    save_image(out, name)


def main() -> None:
    img = crop(FIGS / "kodim23.png")
    save_seen(img, jittered(N), "intro_seen.png")
    save_dots(img, jittered(N), "knob_grid.png")
    save_dots(img, draw_q(N), "knob_q.png", n_floor=round(EPS * N))
    save_image(img, "knob_y.png")
    save_image(rank_transform(img), "knob_T.png")
    mu = float(np.sqrt(2))
    save_toy(0.0, False, "toy_base_raw.png", "#8B8B87")
    save_toy(0.0, True, "toy_base_sq.png", ORANGE)
    save_toy(mu, False, "toy_shift_raw.png", BLUE)
    save_toy(mu, True, "toy_shift_sq.png", GREEN)


if __name__ == "__main__":
    main()
