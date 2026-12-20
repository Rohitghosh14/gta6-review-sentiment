import { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
import { gsap } from 'gsap';
import { useGSAP } from '@gsap/react';
import {
  ApiClientError,
  OFFLINE_COMMAND,
  fetchHealth,
  predictReview,
  type ModelAvailability,
} from '../api/client';

const ThinkingOrb = lazy(() =>
  import('thinking-orbs').then((m) => ({ default: m.ThinkingOrb }))
);
import {
  MODELS,
  SAMPLE_REVIEWS,
  type ModelId,
  type Platform,
  type PredictionView,
  type SentimentLabel,
} from '../content/samples';
import { SentimentGlyph } from './SentimentGlyph';

gsap.registerPlugin(useGSAP);

const SENTIMENT_ORDER: SentimentLabel[] = ['negative', 'mixed', 'positive'];

type OutputState =
  | { kind: 'result'; data: PredictionView }
  | { kind: 'empty' }
  | { kind: 'loading'; modelName: string; coldLoad: boolean }
  | { kind: 'error'; errorKind: 'offline' | 'missing_model' | 'validation' | 'other'; message: string };

/** Interactive sentiment workbench with live FastAPI calls, orb loading, and error states. */
export function AnalyserTool() {
  const [reviewText, setReviewText] = useState(SAMPLE_REVIEWS[2].text);
  const [platform, setPlatform] = useState<Platform>('playstation-5');
  const [modelId, setModelId] = useState<ModelId>('tfidf');
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [modelStatuses, setModelStatuses] = useState<Record<ModelId, ModelAvailability> | null>(null);
  const [output, setOutput] = useState<OutputState>({
    kind: 'result',
    data: SAMPLE_REVIEWS[2].preview.tfidf,
  });

  const workbenchRef = useRef<HTMLDivElement>(null);
  const probsRef = useRef<HTMLDivElement>(null);
  const inFlightRef = useRef(false);
  const requestSeqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  const selectedModelMeta = MODELS.find((m) => m.id === modelId) ?? MODELS[0];
  const isLoading = output.kind === 'loading';
  const charCount = reviewText.length;

  // Probe backend availability once on mount; fallback cleanly to offline preview until submitted
  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then((health) => {
        setApiOnline(true);
        setModelStatuses(health.models);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setApiOnline(false);
      });
    return () => controller.abort();
  }, []);

  const cancelInFlight = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    inFlightRef.current = false;
    requestSeqRef.current += 1;
  }, []);

  const runAnalysis = useCallback(
    async (textOverride?: string, modelOverride?: ModelId, platformOverride?: Platform) => {
      if (inFlightRef.current) return;

      const textToSend = textOverride ?? reviewText;
      const targetModel = modelOverride ?? modelId;
      const targetPlatform = platformOverride ?? platform;
      const modelMeta = MODELS.find((m) => m.id === targetModel) ?? MODELS[0];

      const trimmed = textToSend.trim();
      if (!trimmed) {
        setOutput({
          kind: 'error',
          errorKind: 'validation',
          message: 'Enter 1 to 5,000 non-whitespace characters before running analysis.',
        });
        return;
      }
      if (trimmed.length > 5000) {
        setOutput({
          kind: 'error',
          errorKind: 'validation',
          message: 'Review exceeds 5,000 characters after trimming.',
        });
        return;
      }

      cancelInFlight();
      const seq = requestSeqRef.current;
      const controller = new AbortController();
      abortRef.current = controller;
      inFlightRef.current = true;
      const coldLoad = modelStatuses?.[targetModel] !== 'loaded';
      setOutput({ kind: 'loading', modelName: modelMeta.name, coldLoad });

      try {
        const res = await predictReview(
          { text: textToSend, platform: targetPlatform, model: targetModel },
          controller.signal
        );
        if (requestSeqRef.current !== seq) return;

        setApiOnline(true);
        setModelStatuses((prev) => ({
          ...(prev ?? {
            tfidf: 'available',
            distilbert_en: 'available',
            distilbert_multi: 'available',
          }),
          [targetModel]: 'loaded',
        }));
        setOutput({
          kind: 'result',
          data: {
            label: res.label,
            probabilities: res.probabilities,
            latencyMs: Math.round(res.latency_ms),
            language: res.detected_language,
            warnings: res.warnings,
            why: res.why,
            truncated: res.truncated,
            source: 'live',
          },
        });
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (requestSeqRef.current !== seq) return;

        if (err instanceof ApiClientError) {
          if (err.kind === 'offline') {
            setApiOnline(false);
            setOutput({ kind: 'error', errorKind: 'offline', message: err.message });
          } else if (err.kind === 'missing_model') {
            setApiOnline(true);
            setOutput({ kind: 'error', errorKind: 'missing_model', message: err.message });
          } else if (err.kind === 'validation') {
            setApiOnline(true);
            setOutput({ kind: 'error', errorKind: 'validation', message: err.message });
          } else {
            setOutput({ kind: 'error', errorKind: 'other', message: err.message });
          }
          return;
        }

        setOutput({
          kind: 'error',
          errorKind: 'other',
          message: 'Unexpected error while requesting prediction.',
        });
      } finally {
        if (requestSeqRef.current === seq) {
          inFlightRef.current = false;
          abortRef.current = null;
        }
      }
    },
    [cancelInFlight, modelId, modelStatuses, platform, reviewText]
  );

  // Subtle bar sweep animation on new prediction results unless reduced motion is active
  useGSAP(
    () => {
      if (output.kind !== 'result' || !probsRef.current) return;
      if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return;
      const fills = probsRef.current.querySelectorAll('.prob-fill');
      const tween = gsap.from(fills, {
        scaleX: 0,
        duration: 0.24,
        stagger: 0.04,
        ease: 'power3.out',
        clearProps: 'transform',
      });
      return () => tween.kill();
    },
    {
      dependencies: [
        output.kind === 'result'
          ? `${output.data.label}:${output.data.probabilities.negative}:${output.data.probabilities.mixed}:${output.data.probabilities.positive}:${output.data.source}`
          : '',
      ],
      scope: probsRef,
    }
  );

  const handleModelSwitch = (nextId: ModelId) => {
    if (inFlightRef.current) {
      // Abort stale in-flight prediction so the old model never paints over the newly picked one
      cancelInFlight();
      const sampleMatch = SAMPLE_REVIEWS.find((s) => s.text === reviewText);
      if (sampleMatch && apiOnline === false) {
        setOutput({ kind: 'result', data: sampleMatch.preview[nextId] });
      } else if (!reviewText.trim()) {
        setOutput({ kind: 'empty' });
      } else {
        setOutput({ kind: 'empty' });
      }
    } else if (apiOnline === false) {
      const sampleMatch = SAMPLE_REVIEWS.find((s) => s.text === reviewText);
      if (sampleMatch) {
        setOutput({ kind: 'result', data: sampleMatch.preview[nextId] });
      }
    }
    setModelId(nextId);
  };

  const handlePlatformSwitch = (nextPlatform: Platform) => {
    if (inFlightRef.current) {
      cancelInFlight();
      setOutput({ kind: 'empty' });
    }
    setPlatform(nextPlatform);
  };

  const handleSampleClick = (sampleText: string) => {
    setReviewText(sampleText);
    if (apiOnline === false) {
      cancelInFlight();
      const match = SAMPLE_REVIEWS.find((s) => s.text === sampleText);
      if (match) {
        setOutput({ kind: 'result', data: match.preview[modelId] });
      }
      return;
    }
    if (inFlightRef.current) {
      cancelInFlight();
    }
    void runAnalysis(sampleText, modelId, platform);
  };

  const handleClear = () => {
    cancelInFlight();
    setReviewText('');
    setOutput({ kind: 'empty' });
  };

  return (
    <section id="analyser" className="tool-section" aria-labelledby="analyser-heading" ref={workbenchRef}>
      <div className="container">
        <div className="section-header">
          <h2 id="analyser-heading" className="section-title">
            Sentiment analyser
          </h2>
          <p className="section-note">Negative 0-3, mixed 4-6, positive 7-10.</p>
        </div>

        <div className="grid-12">
          <div className="tool-input-col">
            <div>
              <div className="field-head">
                <label htmlFor="review-input" className="field-label">
                  Metacritic review text
                </label>
                <div className="field-actions">
                  {reviewText.length > 0 && (
                    <button type="button" className="btn-ghost" onClick={handleClear}>
                      Clear
                    </button>
                  )}
                  <span className="mono-stat" aria-live="off">
                    {charCount} / 5,000
                  </span>
                </div>
              </div>
              <textarea
                id="review-input"
                className="review-textarea"
                maxLength={5000}
                value={reviewText}
                onChange={(e) => {
                  const next = e.target.value;
                  setReviewText(next);
                  if (!next.trim() && output.kind !== 'loading') {
                    setOutput({ kind: 'empty' });
                  }
                }}
                onKeyDown={(e) => {
                  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                    e.preventDefault();
                    void runAnalysis();
                  }
                }}
                placeholder="Paste a PS5 or Xbox Series X user review..."
              />
            </div>

            <div className="chip-row" aria-label="Sample reviews">
              {SAMPLE_REVIEWS.map((sample) => (
                <button
                  type="button"
                  key={sample.id}
                  className="sample-chip"
                  aria-pressed={reviewText === sample.text}
                  onClick={() => handleSampleClick(sample.text)}
                >
                  {sample.label}
                </button>
              ))}
            </div>

            <div className="controls-grid">
              <div>
                <div className="field-label" id="platform-label">
                  Platform
                </div>
                <div className="t-tabs" role="tablist" aria-labelledby="platform-label">
                  <span
                    className="t-tabs-pill"
                    data-index={platform === 'playstation-5' ? '0' : '1'}
                    aria-hidden="true"
                  />
                  <button
                    type="button"
                    role="tab"
                    className="t-tab"
                    aria-selected={platform === 'playstation-5'}
                    tabIndex={platform === 'playstation-5' ? 0 : -1}
                    onClick={() => handlePlatformSwitch('playstation-5')}
                    onKeyDown={(e) => {
                      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
                        e.preventDefault();
                        handlePlatformSwitch('xbox-series-x');
                        (e.currentTarget.nextElementSibling as HTMLElement | null)?.focus();
                      }
                    }}
                  >
                    PS5
                  </button>
                  <button
                    type="button"
                    role="tab"
                    className="t-tab"
                    aria-selected={platform === 'xbox-series-x'}
                    tabIndex={platform === 'xbox-series-x' ? 0 : -1}
                    onClick={() => handlePlatformSwitch('xbox-series-x')}
                    onKeyDown={(e) => {
                      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
                        e.preventDefault();
                        handlePlatformSwitch('playstation-5');
                        (e.currentTarget.previousElementSibling as HTMLElement | null)?.focus();
                      }
                    }}
                  >
                    Xbox Series X
                  </button>
                </div>
              </div>

              <div>
                <div className="field-label" id="model-label">
                  Model
                </div>
                <div className="model-list" role="radiogroup" aria-labelledby="model-label">
                  {MODELS.map((m) => {
                    const mState = modelStatuses?.[m.id];
                    return (
                      <label
                        key={m.id}
                        className="model-option"
                        data-checked={modelId === m.id}
                      >
                        <input
                          type="radio"
                          name="model"
                          value={m.id}
                          checked={modelId === m.id}
                          onChange={() => handleModelSwitch(m.id)}
                          className="model-radio"
                        />
                        <span className="model-copy">
                          <span className="model-name-row">
                            <span className="model-name">
                              {m.name}
                              {mState === 'missing' ? ' (missing)' : ''}
                            </span>
                            <span className="model-f1">{m.metricBadge}</span>
                          </span>
                          <span className="model-desc">{m.shortDesc}</span>
                        </span>
                      </label>
                    );
                  })}
                </div>
              </div>
            </div>

            <div className="submit-bar">
              <span className="shortcut-hint">Ctrl+Enter to analyse</span>
              <button
                type="button"
                className="btn-primary"
                disabled={isLoading}
                onClick={() => void runAnalysis()}
              >
                {isLoading ? 'Analysing…' : 'Analyse'}
              </button>
            </div>
          </div>

          <div className="tool-output-col" aria-live="polite" aria-busy={isLoading}>
            {output.kind === 'loading' && (
              <div className="state-panel" role="status">
                <Suspense fallback={<span className="orb-fallback" aria-hidden="true" />}>
                  <ThinkingOrb
                    state="searching"
                    size={32}
                    theme="dark"
                    color="#f4edf5"
                    aria-label="Analysing review"
                  />
                </Suspense>
                <div className="state-copy">
                  <p className="state-title">
                    {output.coldLoad ? 'Loading model' : 'Analysing review'}
                  </p>
                  <p className="state-desc">
                    {output.coldLoad
                      ? `Loading ${output.modelName} weights on first request…`
                      : `Running ${output.modelName}…`}
                  </p>
                </div>
              </div>
            )}

            {output.kind === 'empty' && (
              <div className="state-panel">
                <div className="state-copy">
                  <p className="state-title">Ready to analyse</p>
                  <p className="state-desc">
                    Paste a review or choose one of the four samples, then run {selectedModelMeta.name}.
                  </p>
                </div>
              </div>
            )}

            {output.kind === 'error' && (
              <div className="state-panel state-panel--error" role="alert">
                <div className="state-copy">
                  <p className="state-title">
                    {output.errorKind === 'offline'
                      ? 'Backend API is offline'
                      : output.errorKind === 'missing_model'
                        ? 'Model weights missing'
                        : output.errorKind === 'validation'
                          ? 'Check review input'
                          : 'Prediction failed'}
                  </p>
                  <p className="state-desc">{output.message}</p>
                  {output.errorKind === 'offline' && (
                    <pre className="cmd-snippet">{OFFLINE_COMMAND}</pre>
                  )}
                </div>
              </div>
            )}

            {output.kind === 'result' && (
              <>
                <div className="verdict-header">
                  <div className="verdict-badge">
                    <span className={`verdict-word verdict-word--${output.data.label}`}>
                      <SentimentGlyph label={output.data.label} />
                    </span>
                    <span className={`verdict-word verdict-word--${output.data.label}`}>
                      {output.data.label.charAt(0).toUpperCase() + output.data.label.slice(1)}
                    </span>
                  </div>
                  <div className="verdict-meta">
                    <span className="mono-stat">
                      {(Math.round(output.data.probabilities[output.data.label] * 1000) / 10).toFixed(1)}% confidence
                    </span>
                    <span className="mono-stat">
                      {output.data.latencyMs} ms
                      {output.data.language && output.data.language !== 'unknown'
                        ? ` (${output.data.language})`
                        : ''}
                      {output.data.source === 'offline-preview' && apiOnline === false ? ' | offline' : ''}
                    </span>
                  </div>
                </div>

                <div className="prob-list" ref={probsRef} aria-label="Class probabilities">
                  {SENTIMENT_ORDER.map((cls) => {
                    const prob = output.data.probabilities[cls];
                    const pct = (prob * 100).toFixed(1);
                    return (
                      <div className="prob-row" key={cls}>
                        <span className="prob-label">
                          <SentimentGlyph label={cls} />
                          <span>{cls.charAt(0).toUpperCase() + cls.slice(1)}</span>
                        </span>
                        <div className="prob-track" aria-hidden="true">
                          <div
                            className={`prob-fill prob-fill--${cls}`}
                            style={{ width: `${(prob * 100).toFixed(2)}%` }}
                          />
                        </div>
                        <span className="prob-pct">{pct}%</span>
                      </div>
                    );
                  })}
                </div>

                {output.data.why && output.data.why.length > 0 && (
                  <div className="why-strip" aria-label="Top contributing TF-IDF terms">
                    <span className="field-label">Why (top words)</span>
                    <div className="why-tokens">
                      {output.data.why.map((item) => (
                        <span className="why-token" key={item.term}>
                          {item.term}
                          {typeof item.score === 'number'
                            ? ` (${item.score >= 0 ? '+' : ''}${item.score.toFixed(2)})`
                            : ''}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                <p className="mixed-note">
                  Mixed (4-6 score): ~10% of reviews, lowest F1 (0.352 TF-IDF, 0.366 DistilBERT).
                </p>

                {output.data.warnings.length > 0 && (
                  <ul className="warning-strip" role="note" aria-label="Prediction warnings">
                    {output.data.warnings.map((warn) => (
                      <li key={warn}>{warn}</li>
                    ))}
                  </ul>
                )}
              </>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
