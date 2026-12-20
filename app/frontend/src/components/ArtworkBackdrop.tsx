import type { ResponsiveArtwork } from '../content/media';

interface ArtworkBackdropProps {
  artwork: ResponsiveArtwork | null;
  variant: 'hero' | 'results' | 'limits';
  alt: string;
  eager?: boolean;
  strongScrim?: boolean;
}

/** Renders local responsive WebP/AVIF artwork when present, or a crisp Vice-Dusk CSS/SVG horizon fallback. */
export function ArtworkBackdrop({
  artwork,
  variant,
  alt,
  eager = false,
  strongScrim = false,
}: ArtworkBackdropProps) {
  const isHero = variant === 'hero';
  const wrapClass = isHero ? 'hero-backdrop' : 'band-backdrop';
  const scrimClass = isHero
    ? 'hero-scrim'
    : strongScrim
      ? 'band-scrim band-scrim--strong'
      : 'band-scrim';
  const imgClass = isHero
    ? 'hero-img'
    : variant === 'results'
      ? 'band-img band-img--results'
      : 'band-img band-img--limits';

  if (artwork) {
    return (
      <div className={wrapClass} aria-hidden="true">
        <picture>
          {artwork.avifSrcSet && (
            <source type="image/avif" srcSet={artwork.avifSrcSet} sizes="100vw" />
          )}
          {artwork.webpSrcSet && (
            <source type="image/webp" srcSet={artwork.webpSrcSet} sizes="100vw" />
          )}
          <img
            src={artwork.fallbackSrc}
            width={1920}
            height={1080}
            fetchPriority={eager ? 'high' : undefined}
            loading={eager ? undefined : 'lazy'}
            alt={alt}
            className={imgClass}
          />
        </picture>
        <div className={scrimClass} />
      </div>
    );
  }

  return (
    <div className={wrapClass} aria-hidden="true">
      <div className={`dusk-fallback dusk-fallback--${variant}`}>
        <svg
          className="dusk-fallback-svg"
          viewBox="0 0 1920 1080"
          preserveAspectRatio="xMidYMid slice"
          focusable="false"
        >
          <defs>
            <linearGradient id={`dusk-sky-${variant}`} x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="#130e19" />
              <stop offset="48%" stopColor="#1d1327" />
              <stop offset="78%" stopColor={variant === 'limits' ? '#2c1732' : '#4a1e3e'} />
              <stop offset="100%" stopColor={variant === 'limits' ? '#49223c' : '#8e3b56'} />
            </linearGradient>
            <linearGradient id={`dusk-glow-${variant}`} x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor="#c45c6a" stopOpacity={variant === 'hero' ? '0.32' : '0.16'} />
              <stop offset="100%" stopColor="#130e19" stopOpacity="0" />
            </linearGradient>
          </defs>

          <rect width="1920" height="1080" fill={`url(#dusk-sky-${variant})`} />
          <rect
            x="0"
            y={variant === 'hero' ? '560' : '480'}
            width="1920"
            height="340"
            fill={`url(#dusk-glow-${variant})`}
          />

          {variant === 'hero' && (
            <>
              <circle cx="1520" cy="610" r="148" fill="#d9756c" fillOpacity="0.24" />
              <path
                d="M1120 790 H1920 M1210 822 H1920 M1300 858 H1920 M1380 902 H1920"
                stroke="#f4edf5"
                strokeOpacity="0.08"
                strokeWidth="1.5"
              />
              {/* Architectural coastal towers & dusk palm silhouettes on right third */}
              <path
                d="M1285 790 V620 H1345 V790 M1370 790 V530 H1440 V790 M1460 790 V585 H1515 V790 M1620 790 V490 H1690 V790 M1715 790 V600 H1775 V790"
                fill="#130e19"
                fillOpacity="0.72"
              />
              <path
                d="M1795 920 C1780 760 1790 610 1815 470"
                stroke="#130e19"
                strokeWidth="10"
                fill="none"
                strokeOpacity="0.82"
              />
              <path
                d="M1815 470 C1745 435 1675 450 1630 492 C1705 478 1765 480 1815 470 Z M1815 470 C1760 398 1705 375 1648 390 C1725 415 1775 442 1815 470 Z M1815 470 C1855 405 1898 395 1940 422 C1885 435 1850 452 1815 470 Z M1815 470 C1882 452 1922 475 1955 520 C1895 495 1852 482 1815 470 Z"
                fill="#130e19"
                fillOpacity="0.82"
              />
            </>
          )}

          {variant === 'results' && (
            <path
              d="M0 720 H1920 M0 770 H1920 M0 835 H1920"
              stroke="#e4b7c9"
              strokeOpacity="0.06"
              strokeWidth="1"
            />
          )}

          {variant === 'limits' && (
            <path
              d="M0 320 H1920 M0 680 H1920 M1420 0 V1080"
              stroke="#e4b7c9"
              strokeOpacity="0.05"
              strokeWidth="1"
            />
          )}
        </svg>
      </div>
      <div className={scrimClass} />
    </div>
  );
}
