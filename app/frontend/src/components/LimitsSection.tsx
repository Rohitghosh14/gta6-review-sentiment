import { LIMITS_ARTWORK } from '../content/media';
import { LIMITATION_ITEMS } from '../content/samples';
import { ArtworkBackdrop } from './ArtworkBackdrop';

/** Plain, transparent list of known dataset and model constraints. */
export function LimitsSection() {
  return (
    <section id="limits" className="band-section band-section--limits reveal-section" aria-labelledby="limits-heading">
      <ArtworkBackdrop
        artwork={LIMITS_ARTWORK}
        variant="limits"
        alt="Dimmed rooftop party illustration behind the project limitations list"
        strongScrim
      />

      <div className="container band-inner">
        <div className="section-header">
          <h2 id="limits-heading" className="section-title">
            Where the models stop
          </h2>
          <p className="section-note">
            Documented ceilings from the project experiments. This is a sentiment classifier, not a review-bomb detector.
          </p>
        </div>

        <ul className="limits-list">
          {LIMITATION_ITEMS.map((item) => (
            <li className="limit-row" key={item.title}>
              <h3 className="limit-title">{item.title}</h3>
              <p className="limit-body">{item.body}</p>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
