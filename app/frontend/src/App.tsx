import { useRef } from 'react';
import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { useGSAP } from '@gsap/react';
import { AnalyserTool } from './components/AnalyserTool';
import { ArtworkBackdrop } from './components/ArtworkBackdrop';
import { LimitsSection } from './components/LimitsSection';
import { PipelineSection } from './components/PipelineSection';
import { ResultsSection } from './components/ResultsSection';
import { SplitHeadline } from './components/SplitText';
import { HAS_ANY_ARTWORK, HERO_ARTWORK } from './content/media';

gsap.registerPlugin(ScrollTrigger, useGSAP);

/** Single-page GTA VI Metacritic review sentiment explorer and benchmark report. */
export function App() {
  const shellRef = useRef<HTMLDivElement>(null);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        const sections = gsap.utils.toArray<HTMLElement>('.reveal-section');
        const triggers = sections.map((sec) =>
          gsap.from(sec, {
            opacity: 0,
            y: 14,
            duration: 0.26,
            ease: 'power2.out',
            clearProps: 'transform,opacity',
            scrollTrigger: {
              trigger: sec,
              start: 'top 88%',
              once: true,
            },
          })
        );
        return () => {
          triggers.forEach((t) => {
            t.scrollTrigger?.kill();
            t.kill();
          });
        };
      });
      return () => mm.revert();
    },
    { scope: shellRef }
  );

  return (
    <div className="page-shell" ref={shellRef}>
      <a className="skip-link" href="#analyser">
        Skip to analyser
      </a>

      <header className="topbar">
        <div className="container topbar-inner">
          <div className="brand-group">
            <a href="#top" className="wordmark">
              Review Reader
            </a>
            <span className="fan-tag">Fan project</span>
          </div>
          <nav className="topbar-nav" aria-label="Primary">
            <a href="#analyser" className="nav-link nav-link--section">
              Analyser
            </a>
            <a href="#results" className="nav-link nav-link--section">
              Results
            </a>
            <a href="#how-it-works" className="nav-link nav-link--section">
              How it works
            </a>
            <a href="#limits" className="nav-link nav-link--section">
              Limits
            </a>
            <a
              href="https://github.com/Rohitghosh14/gta6-review-sentiment"
              target="_blank"
              rel="noreferrer"
              className="nav-link"
            >
              GitHub
            </a>
          </nav>
        </div>
      </header>

      <main id="top">
        <section className="hero" aria-label="Introduction">
          <ArtworkBackdrop
            artwork={HERO_ARTWORK}
            variant="hero"
            alt="Illustrated duo wearing bandanas walking beside a dusk gas station under a pink-violet sky"
            eager
          />

          <div className="container hero-inner">
            <div className="grid-12">
              <div className="hero-copy">
                <SplitHeadline
                  text="Read the noise behind 50,801 reviews."
                  className="hero-headline"
                />
                <p className="hero-lede">
                  Three sentiment models trained on GTA VI Metacritic user scores: compare a
                  fast TF-IDF baseline against fine-tuned DistilBERT.
                </p>
                <div className="hero-actions">
                  <a href="#analyser" className="btn-primary">
                    Open the analyser
                  </a>
                </div>
              </div>
            </div>
          </div>
        </section>

        <AnalyserTool />
        <ResultsSection />
        <PipelineSection />
        <LimitsSection />
      </main>

      <footer className="site-footer">
        <div className="container footer-inner">
          <div className="footer-top">
            <span className="footer-stack">
              FastAPI, scikit-learn, Hugging Face Transformers, React, TypeScript, Vite
            </span>
            <a
              href="https://github.com/Rohitghosh14/gta6-review-sentiment"
              target="_blank"
              rel="noreferrer"
              className="nav-link"
            >
              Source on GitHub
            </a>
          </div>
          <p className="footer-disclaimer">
            Fan-made portfolio project. Not affiliated with or endorsed by Rockstar Games or
            Take-Two Interactive.
            {HAS_ANY_ARTWORK
              ? ' Artwork is official promotional material, © Rockstar Games, used for non-commercial portfolio purposes only.'
              : ''}
          </p>
        </div>
      </footer>
    </div>
  );
}

export default App;
