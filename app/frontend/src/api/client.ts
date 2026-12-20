import type { ModelId, Platform, SentimentLabel } from '../content/samples';

export type ModelAvailability = 'loaded' | 'available' | 'missing';

export interface HealthResponse {
  status: 'ok' | 'degraded';
  models: Record<ModelId, ModelAvailability>;
}

export interface ApiModelInfo {
  id: ModelId;
  name: string;
  description: string;
  available: boolean;
  status: ModelAvailability;
  languages: string;
  test_set: string;
  macro_f1: number;
  baseline_macro_f1: number | null;
}

export interface SignalContribution {
  term: string;
  score: number;
}

export interface PredictResponse {
  label: SentimentLabel;
  probabilities: Record<SentimentLabel, number>;
  model: ModelId;
  latency_ms: number;
  truncated: boolean;
  detected_language: string;
  warnings: string[];
  why: SignalContribution[] | null;
}

export type ApiErrorKind =
  | 'offline'
  | 'missing_model'
  | 'validation'
  | 'payload_too_large'
  | 'rate_limit'
  | 'server';

export class ApiClientError extends Error {
  readonly kind: ApiErrorKind;
  readonly status?: number;

  constructor(kind: ApiErrorKind, message: string, status?: number) {
    super(message);
    this.name = 'ApiClientError';
    this.kind = kind;
    this.status = status;
  }
}

export const OFFLINE_COMMAND = 'uv run --group app uvicorn app.api.main:app --port 8000';

const API_BASE = ((import.meta as { env?: Record<string, string | undefined> }).env?.VITE_API_BASE ?? '/api').replace(/\/$/, '');

async function parseErrorDetail(resp: Response): Promise<string> {
  try {
    const body = (await resp.json()) as { detail?: unknown };
    if (typeof body.detail === 'string') return body.detail;
    if (Array.isArray(body.detail) && body.detail.length > 0) {
      const first = body.detail[0] as { msg?: unknown };
      if (typeof first?.msg === 'string') return first.msg;
    }
  } catch {
    // Non-JSON proxy or error response
  }
  return `Request failed with status ${resp.status}.`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let resp: Response;
  try {
    resp = await fetch(`${API_BASE}${path}`, init);
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiClientError(
      'offline',
      `Backend API is offline. Start it with: ${OFFLINE_COMMAND}`
    );
  }

  if (!resp.ok) {
    // Vite dev/preview returns 500/502/504 with empty or non-FastAPI body when :8000 refuses connections
    const clonedText = await resp.clone().text().catch(() => '');
    if (
      (resp.status === 500 || resp.status === 502 || resp.status === 504) &&
      !clonedText.trimStart().startsWith('{')
    ) {
      throw new ApiClientError(
        'offline',
        `Backend API is offline. Start it with: ${OFFLINE_COMMAND}`,
        resp.status
      );
    }

    const detail = await parseErrorDetail(resp);
    if (resp.status === 503) {
      throw new ApiClientError('missing_model', detail, resp.status);
    }
    if (resp.status === 422) {
      throw new ApiClientError('validation', detail, resp.status);
    }
    if (resp.status === 413) {
      throw new ApiClientError('payload_too_large', detail, resp.status);
    }
    if (resp.status === 429) {
      throw new ApiClientError('rate_limit', detail, resp.status);
    }
    throw new ApiClientError('server', detail, resp.status);
  }

  return (await resp.json()) as T;
}

/** Query current backend health and model availability. */
export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/health', { signal });
}

/** Query configured model metadata and test-set metrics from backend. */
export async function fetchModels(signal?: AbortSignal): Promise<{ models: ApiModelInfo[] }> {
  return requestJson<{ models: ApiModelInfo[] }>('/models', { signal });
}

/** Run live review sentiment inference against FastAPI. */
export async function predictReview(
  payload: { text: string; platform: Platform; model: ModelId },
  signal?: AbortSignal
): Promise<PredictResponse> {
  return requestJson<PredictResponse>('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
}
