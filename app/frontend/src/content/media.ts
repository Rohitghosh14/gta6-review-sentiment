export interface ResponsiveArtwork {
  avifSrcSet: string;
  webpSrcSet: string;
  fallbackSrc: string;
}

const optimizedModules = import.meta.glob<string>(
  '../assets/optimized/*.{avif,webp}',
  { eager: true, import: 'default' }
);

const WIDTHS = [640, 1280, 1920] as const;

function resolveArtwork(prefix: 'hero' | 'results-bg' | 'limits-bg'): ResponsiveArtwork | null {
  const get = (width: number, ext: 'avif' | 'webp'): string | undefined =>
    optimizedModules[`../assets/optimized/${prefix}-${width}.${ext}`];

  const avifEntries = WIDTHS.map((w) => {
    const src = get(w, 'avif');
    return src ? `${src} ${w}w` : null;
  }).filter((v): v is string => v !== null);

  const webpEntries = WIDTHS.map((w) => {
    const src = get(w, 'webp');
    return src ? `${src} ${w}w` : null;
  }).filter((v): v is string => v !== null);

  const fallbackSrc =
    get(1280, 'webp') ??
    get(1920, 'webp') ??
    get(640, 'webp') ??
    get(1280, 'avif') ??
    get(1920, 'avif') ??
    get(640, 'avif');

  if (!fallbackSrc) {
    return null;
  }

  return {
    avifSrcSet: avifEntries.join(', '),
    webpSrcSet: webpEntries.join(', '),
    fallbackSrc,
  };
}

export const HERO_ARTWORK = resolveArtwork('hero');
export const RESULTS_ARTWORK = resolveArtwork('results-bg');
export const LIMITS_ARTWORK = resolveArtwork('limits-bg');
export const HAS_ANY_ARTWORK = Boolean(HERO_ARTWORK || RESULTS_ARTWORK || LIMITS_ARTWORK);
