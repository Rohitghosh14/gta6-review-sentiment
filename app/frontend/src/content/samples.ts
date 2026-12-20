export type Platform = 'playstation-5' | 'xbox-series-x';
export type ModelId = 'tfidf' | 'distilbert_en' | 'distilbert_multi';
export type SentimentLabel = 'negative' | 'mixed' | 'positive';

export interface WhySignal {
  term: string;
  score?: number;
}

export interface PredictionView {
  label: SentimentLabel;
  probabilities: Record<SentimentLabel, number>;
  latencyMs: number;
  language: string;
  warnings: string[];
  why: WhySignal[] | null;
  truncated?: boolean;
  source?: 'live' | 'offline-preview';
}

export interface SampleReview {
  id: string;
  label: string;
  text: string;
  preview: Record<ModelId, PredictionView>;
}

export interface ModelMeta {
  id: ModelId;
  name: string;
  shortDesc: string;
  metricBadge: string;
}

/* Honest test-set pairs directly from root README.md */
export const MODELS: ModelMeta[] = [
  {
    id: 'tfidf',
    name: 'TF-IDF + Logistic Regression',
    shortDesc: 'CPU linear baseline (1-2 grams + platform).',
    metricBadge: 'EN (7,824): 0.703 F1 | All-lang (10,156): 0.693 F1',
  },
  {
    id: 'distilbert_en',
    name: 'DistilBERT (English)',
    shortDesc: '135M model tuned on English reviews.',
    metricBadge: 'EN (7,824): 0.701 F1 (vs TF-IDF 0.703)',
  },
  {
    id: 'distilbert_multi',
    name: 'DistilBERT (Multilingual)',
    shortDesc: 'Spanish F1: 0.626 to 0.687 (+0.061; bootstrap range +0.028 to +0.097).',
    metricBadge: 'All-lang (10,156): 0.704 F1 (vs TF-IDF 0.693)',
  },
];

/* Exact user-provided chips with real predictions measured in Phase 0 */
export const SAMPLE_REVIEWS: SampleReview[] = [
  {
    id: 'positive',
    label: 'Masterpiece...',
    text: 'Masterpiece. Best open world ever made.',
    preview: {
      tfidf: {
        label: 'positive',
        probabilities: { negative: 0.0009, mixed: 0.0026, positive: 0.9964 },
        latencyMs: 6,
        language: 'en',
        warnings: [],
        why: [
          { term: 'masterpiece' },
          { term: 'best open' },
          { term: 'open world' },
          { term: 'ever made' },
          { term: 'best' },
        ],
        source: 'offline-preview',
      },
      distilbert_en: {
        label: 'positive',
        probabilities: { negative: 0.003, mixed: 0.0017, positive: 0.9953 },
        latencyMs: 38,
        language: 'en',
        warnings: [],
        why: null,
        source: 'offline-preview',
      },
      distilbert_multi: {
        label: 'positive',
        probabilities: { negative: 0.0043, mixed: 0.0017, positive: 0.994 },
        latencyMs: 39,
        language: 'en',
        warnings: [],
        why: null,
        source: 'offline-preview',
      },
    },
  },
  {
    id: 'negative',
    label: '30 FPS...',
    text: '30 FPS after 13 years? Boring story, total waste of money.',
    preview: {
      tfidf: {
        label: 'negative',
        probabilities: { negative: 0.8779, mixed: 0.1217, positive: 0.0004 },
        latencyMs: 5,
        language: 'en',
        warnings: [],
        why: [
          { term: 'waste of' },
          { term: 'waste' },
          { term: 'boring' },
          { term: 'boring story' },
          { term: 'total waste' },
        ],
        source: 'offline-preview',
      },
      distilbert_en: {
        label: 'negative',
        probabilities: { negative: 0.9364, mixed: 0.0532, positive: 0.0104 },
        latencyMs: 37,
        language: 'en',
        warnings: [],
        why: null,
        source: 'offline-preview',
      },
      distilbert_multi: {
        label: 'negative',
        probabilities: { negative: 0.9339, mixed: 0.0565, positive: 0.0096 },
        latencyMs: 38,
        language: 'en',
        warnings: [],
        why: null,
        source: 'offline-preview',
      },
    },
  },
  {
    id: 'mixed',
    label: 'Great graphics...',
    text: 'Great graphics but the story is weak and it has bugs.',
    preview: {
      tfidf: {
        label: 'mixed',
        probabilities: { negative: 0.2986, mixed: 0.6306, positive: 0.0709 },
        latencyMs: 5,
        language: 'en',
        warnings: [],
        why: [
          { term: 'but the' },
          { term: 'great graphics' },
          { term: 'is weak' },
          { term: 'bugs' },
          { term: 'story is' },
        ],
        source: 'offline-preview',
      },
      distilbert_en: {
        label: 'mixed',
        probabilities: { negative: 0.1314, mixed: 0.8479, positive: 0.0208 },
        latencyMs: 39,
        language: 'en',
        warnings: [],
        why: null,
        source: 'offline-preview',
      },
      distilbert_multi: {
        label: 'mixed',
        probabilities: { negative: 0.0653, mixed: 0.9224, positive: 0.0123 },
        latencyMs: 41,
        language: 'en',
        warnings: [],
        why: null,
        source: 'offline-preview',
      },
    },
  },
  {
    id: 'spanish',
    label: 'Los gráficos...',
    text: 'Los gráficos son increíbles, pero la historia es aburrida.',
    preview: {
      tfidf: {
        label: 'negative',
        probabilities: { negative: 0.584, mixed: 0.0963, positive: 0.3197 },
        latencyMs: 5,
        language: 'es',
        warnings: [
          'Detected language (es). Try DistilBERT (Multilingual) for non-English reviews.',
        ],
        why: [
          { term: 'la' },
          { term: 'son' },
          { term: 'pero' },
          { term: 'historia' },
          { term: 'es' },
        ],
        source: 'offline-preview',
      },
      distilbert_en: {
        label: 'negative',
        probabilities: { negative: 0.6499, mixed: 0.3245, positive: 0.0256 },
        latencyMs: 40,
        language: 'es',
        warnings: [
          'Detected language (es). Try DistilBERT (Multilingual) for non-English reviews.',
        ],
        why: null,
        source: 'offline-preview',
      },
      distilbert_multi: {
        label: 'mixed',
        probabilities: { negative: 0.3206, mixed: 0.6633, positive: 0.0161 },
        latencyMs: 40,
        language: 'es',
        warnings: [],
        why: null,
        source: 'offline-preview',
      },
    },
  },
];

/* Exact benchmark rows sourced verbatim from root README.md */
export const ENGLISH_BENCHMARK = [
  { metric: 'Accuracy', tfidf: '0.820', distilbert: '0.803', winner: 'tfidf' },
  { metric: 'Macro F1', tfidf: '0.703', distilbert: '0.701', winner: 'tfidf' },
  { metric: 'Mixed recall', tfidf: '0.370', distilbert: '0.461', winner: 'distilbert' },
  { metric: 'Mixed precision', tfidf: '0.336', distilbert: '0.303', winner: 'tfidf' },
  { metric: 'Mixed F1', tfidf: '0.352', distilbert: '0.366', winner: 'distilbert' },
  { metric: 'Negative F1', tfidf: '0.847', distilbert: '0.834', winner: 'tfidf' },
  { metric: 'Positive F1', tfidf: '0.909', distilbert: '0.903', winner: 'tfidf' },
] as const;

export const MULTILINGUAL_BENCHMARK = [
  { language: 'All reviews', reviews: '10,156', mixed: '983', baseline: '0.339', tfidf: '0.693', distilbert: '0.704', highlight: false },
  { language: 'English', reviews: '7,819', mixed: '779', baseline: '0.221', tfidf: '0.705', distilbert: '0.708', highlight: false },
  { language: 'Spanish', reviews: '1,106', mixed: '117', baseline: '0.218', tfidf: '0.626', distilbert: '0.687', highlight: true },
  { language: 'Portuguese', reviews: '605', mixed: '38', baseline: '0.283', tfidf: '0.706', distilbert: '0.702', highlight: false },
  { language: 'Other', reviews: '626', mixed: '49', baseline: '0.246', tfidf: '0.632', distilbert: '0.637', highlight: false },
] as const;

export const LIMITATION_ITEMS = [
  {
    title: 'Mixed is weakest',
    body: '~10% of reviews sit at scores 4-6 (mixed F1: 0.352 TF-IDF, 0.366 DistilBERT).',
  },
  {
    title: 'Noisy score borders',
    body: 'Linear accuracy reaches 0.89-0.95 at 0, 1, 9, 10, vs 0.29 at 4 and 0.34 at 7.',
  },
  {
    title: 'English-first split',
    body: 'Spanish gained 0.626 to 0.687 (+0.061; bootstrap range +0.028 to +0.097); others tied.',
  },
  {
    title: 'Not a review-bomb detector',
    body: 'Dropping 5,157 flagged training reviews reduced macro F1 from 0.703 to 0.690.',
  },
  {
    title: 'Launch-period split',
    body: 'Single reviewer-grouped split of 50,801 PS5 and Xbox Series X Metacritic reviews.',
  },
] as const;
