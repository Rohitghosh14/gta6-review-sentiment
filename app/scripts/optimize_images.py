"""Generate optimized WebP and AVIF responsive widths (640, 1280, 1920) from 4K source art."""

from pathlib import Path
from PIL import Image

WIDTHS = (640, 1280, 1920)
IMAGES = {
    "hero": "Jason_and_Lucia_Robbery_landscape.jpg",
    "results-bg": "grand-theft-auto-vi-3840x2160-27824.jpg",
    "limits-bg": "lucia-caminos-party-3840x2160-27159.jpg",
}


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    src_dir = root / "app" / "frontend" / "src" / "assets" / "source"
    out_dir = root / "app" / "frontend" / "src" / "assets" / "optimized"
    out_dir.mkdir(parents=True, exist_ok=True)

    for slug, filename in IMAGES.items():
        src_path = src_dir / filename
        if not src_path.exists():
            raise FileNotFoundError(f"Missing source artwork: {src_path}")
        with Image.open(src_path) as im:
            rgb = im.convert("RGB")
            orig_w, orig_h = rgb.size
            print(f"{slug} ({filename}): {orig_w}x{orig_h}")
            for w in WIDTHS:
                h = round(orig_h * w / orig_w)
                resized = rgb.resize((w, h), Image.Resampling.LANCZOS)

                webp_path = out_dir / f"{slug}-{w}.webp"
                resized.save(webp_path, format="WEBP", quality=80, method=6)

                avif_path = out_dir / f"{slug}-{w}.avif"
                resized.save(avif_path, format="AVIF", quality=58)

                print(
                    f"  {w}x{h}: "
                    f"webp={webp_path.stat().st_size / 1024:.1f} KB, "
                    f"avif={avif_path.stat().st_size / 1024:.1f} KB"
                )


if __name__ == "__main__":
    main()
