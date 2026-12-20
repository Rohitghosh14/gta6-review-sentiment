/* Restrained word reveal inspired by React Bits SplitText without blocking LCP or layout */
import { Fragment, useRef } from 'react';
import { gsap } from 'gsap';
import { useGSAP } from '@gsap/react';

gsap.registerPlugin(useGSAP);

interface SplitTextProps {
  text: string;
  className?: string;
}

export function SplitHeadline({ text, className = '' }: SplitTextProps) {
  const ref = useRef<HTMLHeadingElement>(null);
  const words = text.split(' ');

  useGSAP(
    () => {
      const el = ref.current;
      if (!el) return;
      if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return;

      const nodes = el.querySelectorAll('.split-word');
      const tween = gsap.from(nodes, {
        y: 8,
        duration: 0.24,
        stagger: 0.03,
        ease: 'power2.out',
        clearProps: 'transform',
      });

      return () => tween.kill();
    },
    { dependencies: [text], scope: ref }
  );

  return (
    <h1 ref={ref} className={className}>
      {words.map((word, idx) => (
        <Fragment key={`${word}-${idx}`}>
          <span className="split-word" style={{ display: 'inline-block' }}>
            {word}
          </span>
          {idx < words.length - 1 ? ' ' : ''}
        </Fragment>
      ))}
    </h1>
  );
}
