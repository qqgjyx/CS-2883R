"""Slide figures the paper does not have: the problem and the two knobs on Kodak 23, and the toy channel.

Writes, into figs/:
  intro_seen.png              the only pixels a fit sees: 4,096 on a jittered grid (1.6%), enlarged to 3 x 3
  hook_fit.png, hook_gt.png   the paper's zoom box (Fig. 4) from its stratified fit and from the image, enlarged 6x (nearest)
  knob_grid.png, knob_q.png   4,096 queries on a jittered grid, and from q_delta (Eq. 6 of the paper); the slide draws v
  knob_y.png, knob_T.png      the raw crop, and its rank transform from the 1,024 pilot labels (N/4)
  knob_T_curve.dat            T per color channel on [0, 1], for the curve drawn on the slide
  toy.pdf                     the channel Y = (S + mu) xi for each choice of q and T, and c_1^2 against mu
  mechanism_a.png, _b.png     the two panels of the paper's Fig. 3 (mechanism.pdf), 400 dpi, without panel titles; a raster
                              keeps no clipped text, unlike a trimmed PDF

The query family and the rank transform follow the paper's definitions (Eq. 6; the rank-transform
ablation, "the piecewise-linear empirical distribution function of the pilot labels"). They
illustrate the knobs; they are not the controller's selection for this image.

Run from this folder: python make_figs.py   (numpy, scipy, pillow, matplotlib)
"""

import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image
from scipy.special import ndtr, ndtri

FIGS = Path(__file__).parent / "figs"
SIZE, N, PILOT, EPS = 512, 4096, 1024, 0.5
DELTA, V = 0.75, np.array([-0.82, -0.57])  # largest shift on the paper's grid; example direction
GREEN, ORANGE, BLUE, INK = "#009E73", "#E69F00", "#0072B2", "#1C1C1C"
BOX = (14, 206, 110, 302)  # inside the paper's zoom box on Kodak 23 (Fig. 4), in crop pixels: left, top, right, bottom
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
    """Queries over the paled image; with n_floor, the shifted share is green over a wash of q / p0."""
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


def save_toy(name: str) -> None:
    """Each choice of q (rows) and T (columns): samples, E[T(Y) | S] and its linear fit; right, c_1^2 against mu."""
    for f in ("FiraSans-Light.otf", "FiraSans-Regular.otf"):
        font_manager.fontManager.addfont(f"/usr/local/texlive/2026/texmf-dist/fonts/opentype/public/fira/{f}")
    plt.rcParams.update({"font.family": "Fira Sans", "font.weight": 300, "mathtext.fontset": "cm",
                         "font.size": 10, "axes.linewidth": 0.6, "axes.edgecolor": "#9A9A96"})
    mu, grid = float(np.sqrt(2)), np.linspace(-2.7, 2.7, 200)
    fig = plt.figure(figsize=(5.4, 1.9))
    gs = fig.add_gridspec(2, 2, left=0.14, right=0.6, top=0.86, bottom=0.14, wspace=0.1, hspace=0.25)
    cells = [(0, 0, 0.0, False, "#8B8B87"), (0, 1, 0.0, True, ORANGE), (1, 0, mu, False, BLUE), (1, 1, mu, True, GREEN)]
    for r, c, m, squared, color in cells:
        s, xi = rng.standard_normal(2500), rng.standard_normal(2500)
        y = (s + m) * xi
        ax = fig.add_subplot(gs[r, c])
        ax.scatter(s, y**2 if squared else y, s=1.0, c="#9A9A96", alpha=0.22, linewidths=0, rasterized=True)
        ax.plot(grid, (grid + m) ** 2 if squared else 0 * grid, c=color, lw=2.0)  # E[T(Y) | S]
        ax.plot(grid, (1 + m**2) + 2 * m * grid if squared else 0 * grid, c=INK, lw=0.9, ls=(0, (4, 2)))
        ax.set_xlim(-2.7, 2.7), ax.set_ylim((-0.8, 11) if squared else (-5.5, 5.5))
        ax.set_xticks([]), ax.set_yticks([])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        win = squared and m > 0
        ax.text(0.04, 0.95, r"$c_1^2 = 1/6$" if win else r"$c_1^2 = 0$", transform=ax.transAxes, va="top",
                fontsize=10, color=GREEN if win else INK)
        if r == 0:
            ax.set_title(r"$T(Y) = Y^2$" if squared else r"raw target $Y$", fontsize=10, pad=3)
        if c == 0:
            ax.set_ylabel(r"shifted $q$" if m > 0 else r"base $p_0$", fontsize=10, rotation=0, ha="right", va="center")
        if r == 1:
            ax.set_xlabel(r"hidden $S$", fontsize=9, color="#8B8B87", labelpad=2)
    ax = fig.add_axes([0.745, 0.25, 0.225, 0.62])
    m = np.linspace(0, 4, 300)
    ax.plot(m, 4 * m**2 / (2 * m**4 + 16 * m**2 + 8), c=GREEN, lw=2.0)
    ax.plot([mu, mu], [0, 1 / 6], c="#9A9A96", lw=0.8, ls=(0, (3, 2)))
    ax.plot([mu], [1 / 6], "o", c=INK, ms=3.5)
    ax.annotate("peak", xy=(mu, 1 / 6), xytext=(mu, 0.175), fontsize=9, ha="center", va="bottom")
    ax.set_xlim(0, 4), ax.set_ylim(0, 0.2), ax.set_xticks([0, mu, 4], ["0", r"$\sqrt{2}$", "4"])
    ax.set_yticks([0, 0.1, 1 / 6], ["0", "0.1", r"$1/6$"])
    ax.tick_params(labelsize=9, length=2.5, width=0.6)
    ax.set_xlabel(r"shift $\mu$ of $q$", fontsize=9), ax.set_ylabel(r"linear signal $c_1^2$", fontsize=9, labelpad=5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(FIGS / name, dpi=300), plt.close(fig)


def save_seen(img: np.ndarray, u: np.ndarray, name: str) -> None:
    """The queried pixels in their colors on a light ground; each shown as a 3 x 3 block so it reads."""
    xy = np.minimum((ndtr(u) * SIZE).astype(int), SIZE - 1)
    out = np.full_like(img, 0.94)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            r, c = np.clip(xy[:, 1] + dr, 0, SIZE - 1), np.clip(xy[:, 0] + dc, 0, SIZE - 1)
            out[r, c] = img[xy[:, 1], xy[:, 0]]
    save_image(out, name)


def save_hook(img: np.ndarray, name_fit: str, name_gt: str) -> None:
    """The paper's zoom region, from its stratified fit (Fig. 4) and from the image itself, both enlarged 6x."""
    fit = Image.open(FIGS / "qual_kodim23_stratified.jpg").convert("RGB")
    gt = Image.fromarray((img * 255).round().astype(np.uint8))
    side = 6 * (BOX[2] - BOX[0])
    for im, name in ((fit, name_fit), (gt, name_gt)):
        im.crop(BOX).resize((side, side), Image.NEAREST).save(FIGS / name)


def save_panels() -> None:
    """The two panels of the paper's Fig. 3 as 400-dpi rasters without their titles (points from the top of the page)."""
    k = 400 / 72
    for name, top, bottom in (("mechanism_a", 8.5, 111.0), ("mechanism_b", 127.5, 245.5)):
        subprocess.run(["pdftoppm", "-r", "400", "-png", "-singlefile", "-x", "0", "-y", str(round(top * k)),
                        "-W", str(round(219.2 * k)), "-H", str(round((bottom - top) * k)),
                        str(FIGS / "mechanism.pdf"), str(FIGS / name)], check=True)
    im = Image.open(FIGS / "mechanism_b.png").convert("RGB")  # its y-label rises into the title row: blank the title only
    im.paste((255, 255, 255), (round(40 * k), 0, im.width, round((129.9 - 127.5) * k)))
    im.save(FIGS / "mechanism_b.png")


def main() -> None:
    img = crop(FIGS / "kodim23.png")
    save_seen(img, jittered(N), "intro_seen.png")
    save_hook(img, "hook_fit.png", "hook_gt.png")
    save_dots(img, jittered(N), "knob_grid.png")
    save_dots(img, draw_q(N), "knob_q.png", n_floor=round(EPS * N))
    save_image(img, "knob_y.png")
    save_image(rank_transform(img), "knob_T.png")
    save_toy("toy.pdf")
    save_panels()


if __name__ == "__main__":
    main()
