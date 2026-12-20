"""Sample a Vice City dusk palette from the hero artwork using Pillow + sklearn KMeans."""

from pathlib import Path
import colorsys
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans


def rgb_to_hex(rgb: np.ndarray) -> str:
    r, g, b = [int(round(v)) for v in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def rel_luminance(rgb: np.ndarray) -> float:
    def lin(c: float) -> float:
        c /= 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = [lin(float(v)) for v in rgb]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    hero_path = root / "app" / "frontend" / "src" / "assets" / "source" / "Jason_and_Lucia_Robbery_landscape.jpg"
    with Image.open(hero_path) as im:
        im_small = im.convert("RGB").resize((320, 180), Image.Resampling.LANCZOS)
        arr = np.asarray(im_small, dtype=np.float32).reshape(-1, 3)

    km = KMeans(n_clusters=14, random_state=42, n_init=10)
    labels = km.fit_predict(arr)
    counts = np.bincount(labels)
    order = np.argsort(-counts)

    print("Sampled clusters from Jason_and_Lucia_Robbery_landscape.jpg:")
    print(f"{'Rank':>4}  {'Hex':<9} {'Share':>6}  {'RGB':<15} {'Hue':>5} {'Sat':>5} {'Val':>5} {'Lum':>6}")
    for rank, idx in enumerate(order, 1):
        rgb = km.cluster_centers_[idx]
        share = counts[idx] / len(arr) * 100
        h, s, v = colorsys.rgb_to_hsv(*(rgb / 255.0))
        lum = rel_luminance(rgb)
        rgb_str = f"({int(round(rgb[0]))},{int(round(rgb[1]))},{int(round(rgb[2]))})"
        print(f"{rank:>4}  {rgb_to_hex(rgb):<9} {share:5.1f}%  {rgb_str:<15} {h*360:5.0f} {s:5.2f} {v:5.2f} {lum:6.3f}")

    # Also sample sky/dusk strip (top 40% of image) for sunset pink/peach/violet accents
    with Image.open(hero_path) as im:
        w, h_px = im.size
        sky = im.crop((0, 0, w, int(h_px * 0.42))).convert("RGB").resize((320, 75), Image.Resampling.LANCZOS)
        sky_arr = np.asarray(sky, dtype=np.float32).reshape(-1, 3)

    km_sky = KMeans(n_clusters=8, random_state=42, n_init=10)
    sky_labels = km_sky.fit_predict(sky_arr)
    sky_counts = np.bincount(sky_labels)
    print("\nSky/dusk clusters (top 42%):")
    for rank, idx in enumerate(np.argsort(-sky_counts), 1):
        rgb = km_sky.cluster_centers_[idx]
        share = sky_counts[idx] / len(sky_arr) * 100
        h, s, v = colorsys.rgb_to_hsv(*(rgb / 255.0))
        print(f"{rank:>4}  {rgb_to_hex(rgb):<9} {share:5.1f}%  hue={h*360:3.0f} sat={s:.2f} val={v:.2f}")


if __name__ == "__main__":
    main()
