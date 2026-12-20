import { RESULTS_ARTWORK } from '../content/media';
import { ENGLISH_BENCHMARK, MULTILINGUAL_BENCHMARK } from '../content/samples';
import { ArtworkBackdrop } from './ArtworkBackdrop';
import { CountUpMetric } from './CountUpMetric';

/** Held-out test-set benchmarks directly from the root README. */
export function ResultsSection() {
  return (
    <section id="results" className="band-section band-section--results reveal-section" aria-labelledby="results-heading">
      <ArtworkBackdrop
        artwork={RESULTS_ARTWORK}
        variant="results"
        alt="Nighttime convertible drive scene darkened beneath the held-out benchmark tables"
      />

      <div className="container band-inner">
        <div className="section-header">
          <h2 id="results-heading" className="section-title">
            Held-out test results
          </h2>
          <p className="section-note">One-time evaluation per split.</p>
        </div>

        <div className="stat-strip">
          <div className="stat-cell">
            <span className="stat-value">
              <CountUpMetric value={50801} />
            </span>
            <span className="stat-label">Cleaned reviews</span>
          </div>
          <div className="stat-cell">
            <span className="stat-value">
              <CountUpMetric value={0.703} decimals={3} />
            </span>
            <span className="stat-label">EN TF-IDF F1 (DistilBERT 0.701)</span>
          </div>
          <div className="stat-cell">
            <span className="stat-value">
              <CountUpMetric value={0.687} decimals={3} />
            </span>
            <span className="stat-label">Spanish DistilBERT F1</span>
          </div>
        </div>

        <div className="results-summary">
          <p>
            English DistilBERT tied TF-IDF (0.701 vs 0.703 macro F1 across 7,824 reviews).
          </p>
          <p>
            Spanish gained cleanly: 0.626 to 0.687 (+0.061; bootstrap range +0.028 to +0.097).
          </p>
          <p>
            Mixed (4-6) stayed weakest due to noisy score borders.
          </p>
        </div>

        <div className="tables-grid">
          <div className="table-block">
            <h3 className="table-heading">English test set (7,824 reviews)</h3>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Metric</th>
                    <th scope="col" className="num-col">TF-IDF + LR</th>
                    <th scope="col" className="num-col">DistilBERT</th>
                  </tr>
                </thead>
                <tbody>
                  {ENGLISH_BENCHMARK.map((row) => (
                    <tr key={row.metric}>
                      <td>{row.metric}</td>
                      <td className={`num-col ${row.winner === 'tfidf' ? 'num-best' : ''}`}>{row.tfidf}</td>
                      <td className={`num-col ${row.winner === 'distilbert' ? 'num-best' : ''}`}>{row.distilbert}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="table-block">
            <h3 className="table-heading">All-language test set (10,156 reviews)</h3>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Split</th>
                    <th scope="col" className="num-col">Reviews</th>
                    <th scope="col" className="num-col">Mixed</th>
                    <th scope="col" className="num-col">Majority</th>
                    <th scope="col" className="num-col">TF-IDF</th>
                    <th scope="col" className="num-col">DistilBERT</th>
                  </tr>
                </thead>
                <tbody>
                  {MULTILINGUAL_BENCHMARK.map((row) => {
                    const distWins = Number(row.distilbert) > Number(row.tfidf);
                    return (
                      <tr key={row.language} className={row.highlight ? 'row-highlight' : undefined}>
                        <td>{row.language}</td>
                        <td className="num-col">{row.reviews}</td>
                        <td className="num-col">{row.mixed}</td>
                        <td className="num-col">{row.baseline}</td>
                        <td className={`num-col ${!distWins ? 'num-best' : ''}`}>{row.tfidf}</td>
                        <td className={`num-col ${distWins ? 'num-best' : ''}`}>{row.distilbert}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
