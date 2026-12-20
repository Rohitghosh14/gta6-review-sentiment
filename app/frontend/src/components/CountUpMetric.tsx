/* Restrained React Bits-style numeric counter with reduced-motion fallback */
import { useRef } from 'react';
import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { useGSAP } from '@gsap/react';

gsap.registerPlugin(ScrollTrigger, useGSAP);

interface CountUpMetricProps {
  value: number;
  decimals?: number;
  suffix?: string;
}

/** Animates a single readout once when scrolled into view unless reduced motion is set. */
export function CountUpMetric({ value, decimals = 0, suffix = '' }: CountUpMetricProps) {
  const ref = useRef<HTMLSpanElement>(null);

  const format = (n: number) =>
    decimals > 0
      ? n.toFixed(decimals)
      : Math.round(n).toLocaleString('en-US');

  useGSAP(
    () => {
      const el = ref.current;
      if (!el) return;
      if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
        el.textContent = `${format(value)}${suffix}`;
        return;
      }

      const counter = { current: 0 };
      const tween = gsap.to(counter, {
        current: value,
        duration: 0.34,
        ease: 'power2.out',
        scrollTrigger: {
          trigger: el,
          start: 'top 92%',
          once: true,
        },
        onUpdate: () => {
          el.textContent = `${format(counter.current)}${suffix}`;
        },
        onComplete: () => {
          el.textContent = `${format(value)}${suffix}`;
        },
      });

      return () => {
        tween.scrollTrigger?.kill();
        tween.kill();
      };
    },
    { dependencies: [value, decimals, suffix], scope: ref }
  );

  return (
    <span ref={ref} className="metric-num">
      {format(value)}
      {suffix}
    </span>
  );
}
