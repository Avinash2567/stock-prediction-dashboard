export const API_BASE = (
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"
).replace(/\/$/, "");

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export interface HealthResponse {
  status: string;
  version: string;
  db_configured: boolean;
  db_connected: boolean;
  gemini_key_env_set: boolean;
}

export interface ForecastInfo {
  last_date: string;
  last_close: number | null;
  probability_up: number | null;
  next_close: number | null;
  predicted_return: number | null;
}

export interface DirectionMetrics {
  Accuracy?: number | null;
  Balanced_Accuracy?: number | null;
  Precision?: number | null;
  Recall?: number | null;
  F1?: number | null;
  [key: string]: number | null | undefined;
}

export interface ClassifierScoreRow {
  Model: string;
  "Validation accuracy": number | null;
  "Test accuracy": number | null;
  "Test F1": number | null;
  "Test Brier": number | null;
}

export interface RegressionScoreRow {
  Model: string;
  "Validation MAE": number | null;
  "Test MAE": number | null;
  "Test RMSE": number | null;
  "Test R²": number | null;
  [key: string]: string | number | null | undefined;
}

export interface WalkForwardRow {
  Model: string;
  Folds: number | null;
  "Mean Accuracy": number | null;
  "Min Accuracy": number | null;
  "Max Accuracy": number | null;
  "Mean F1": number | null;
  "Mean Brier": number | null;
}

export interface CalibrationReliabilityPoint {
  bin_center: number | null;
  mean_pred: number | null;
  actual_up_rate: number | null;
  count: number | null;
}

export interface CalibrationInfo {
  method: string;
  raw_test_brier: number | null;
  cal_test_brier: number | null;
  reliability: CalibrationReliabilityPoint[];
}

export interface ShapLocalRow {
  feature: string;
  value: number | null;
  shap_value: number | null;
}

export interface ShapGlobalRow {
  feature: string;
  mean_abs_shap: number | null;
}

export interface ShapInfo {
  base_value: number | null;
  output_space: string;
  local: ShapLocalRow[];
  global: ShapGlobalRow[];
}

export interface BeginnerDriver {
  feature: string;
  label: string;
  analogy: string;
  value: number | null;
  shap_value: number | null;
  effect: string;
}

export interface BeginnerSummary {
  currency_symbol: string;
  base_amount: number;
  prob_up: number | null;
  direction_label: string;
  edge_strength: string;
  annualized_vol: number | null;
  rough_month_drop_pct: number | null;
  rough_month_loss_amt: number | null;
  risk_level: string;
  regime: string;
  regime_note: string;
  top_drivers: BeginnerDriver[];
  honesty_note: string;
}

export interface BacktestCurveRow {
  date: string;
  position: number | null;
  trades: number | null;
  strat_ret: number | null;
  target_return: number | null;
  strategy_equity: number | null;
  buy_hold_equity: number | null;
  strategy_dd: number | null;
  bh_dd: number | null;
}

export interface BacktestMetrics {
  total_return: number | null;
  bh_return: number | null;
  sharpe: number | null;
  sortino: number | null;
  max_drawdown: number | null;
  bh_max_drawdown: number | null;
  n_trades: number | null;
  time_in_market: number | null;
  active_win_rate: number | null;
  profit_factor: number | null;
  final_capital: number | null;
  bh_final_capital: number | null;
}

export interface PriceHistoryRow {
  date: string;
  Open: number | null;
  High: number | null;
  Low: number | null;
  Close: number | null;
  Volume: number | null;
}

export interface AnalysisResponse {
  ticker: string;
  as_of_date: string | null;
  last_close: number | null;
  forecast: ForecastInfo;
  direction: {
    winner: string | null;
    metrics: DirectionMetrics | null;
    scores: ClassifierScoreRow[];
    confusion: number[][];
  };
  regression: {
    winner: string | null;
    scores: RegressionScoreRow[];
  };
  walk_forward: WalkForwardRow[];
  calibration: CalibrationInfo | null;
  shap: ShapInfo | null;
  beginner_summary: BeginnerSummary;
  default_backtest: {
    curve: BacktestCurveRow[];
    metrics: BacktestMetrics;
  };
  price_history: PriceHistoryRow[];
}

export interface BacktestRequest {
  cost_bps?: number;
  threshold?: number;
  initial_capital?: number;
}

export interface BacktestResponse {
  ticker: string;
  period: string;
  params: Required<BacktestRequest>;
  curve: BacktestCurveRow[];
  metrics: BacktestMetrics;
}

export interface BriefingContent {
  headline: string;
  plain_english_summary: string;
  bull_points: string[];
  risk_warnings: string[];
  what_to_check_next: string[];
  edge_label: string;
}

export interface BriefingResponse {
  source: string;
  model: string | null;
  reason: string | null;
  briefing: BriefingContent;
  guardrail_ok: boolean;
}

export interface NewsItem {
  title: string;
  summary: string;
  url: string;
  pub_date: string;
  publisher: string;
  sentiment: string;
  event_type: string;
  one_line_impact: string;
}

export interface NewsAggregate {
  avg_score: number;
  label: string;
  positive: number;
  neutral: number;
  negative: number;
}

export interface SignalConflict {
  status: string;
  severity: string;
  message: string;
}

export interface NewsResponse {
  ticker: string;
  period: string;
  fetch_error: string | null;
  source: string;
  model: string | null;
  reason: string | null;
  overall_summary: string;
  items: NewsItem[];
  aggregate: NewsAggregate;
  conflict: SignalConflict;
}

export interface CompareSeriesRow {
  date: string;
  [ticker: string]: string | number | null;
}

export interface CorrelationRow {
  ticker: string;
  [otherTicker: string]: string | number | null;
}

export interface CompareMetricsRow {
  Ticker: string;
  "Total Return (%)": number | null;
  "CAGR (%)": number | null;
  "Ann. Volatility (%)": number | null;
  Sharpe: number | null;
  "Max Drawdown (%)": number | null;
  "Worst Day (%)": number | null;
  "Best Day (%)": number | null;
}

export interface CompareResponse {
  tickers: string[];
  errors: Record<string, string>;
  overlap_days: number;
  start_date: string;
  end_date: string;
  normalized: CompareSeriesRow[];
  drawdowns: CompareSeriesRow[];
  correlation: CorrelationRow[];
  metrics: CompareMetricsRow[];
  diversification: {
    avg_corr: number;
    label: string;
    note: string;
  };
}

export interface TrackRecordRow {
  id: number;
  ticker: string;
  as_of_date: string;
  model_name: string;
  prob_up: number | null;
  predicted_up: number | null;
  predicted_return: number | null;
  last_close: number | null;
  forecast_close: number | null;
  actual_date: string | null;
  actual_close: number | null;
  actual_return: number | null;
  actual_up: number | null;
  is_correct: boolean | null;
  brier_error: number | null;
  logged_at: string | null;
  resolved_at: string | null;
}

export interface TrackRecordMetrics {
  total_logged: number;
  resolved_count: number;
  pending_count: number;
  live_accuracy: number | null;
  mean_brier: number | null;
  up_calls: number;
  down_calls: number;
}

export interface TrackRecordResponse {
  rows: TrackRecordRow[];
  metrics: TrackRecordMetrics;
}

export interface LogForecastResponse {
  status: string;
  id: number | null;
  ticker: string;
  as_of_date: string;
  model_name: string;
}

export interface ResolveForecastsResponse {
  checked: number;
  resolved: number;
  still_pending: number;
}

export interface RagUploadResponse {
  doc_id: string | null;
  mode: "pgvector" | "memory";
  filename: string;
  page_count: number;
  chunk_count: number;
  status: string;
}

export interface RagDocument {
  doc_id: string;
  mode: "pgvector" | "memory";
  ticker: string;
  filename: string;
  file_hash: string | null;
  page_count: number;
  chunk_count: number;
  uploaded_at: string | null;
}

export interface RagDocumentsResponse {
  ticker: string;
  documents: RagDocument[];
}

export interface RagCitation {
  page: number;
  quote: string;
}

export interface RagChunk {
  page: number;
  chunk_index: number;
  content: string;
  similarity: number;
}

export interface RagAskResponse {
  doc_id: string;
  ticker: string;
  source: string;
  model: string | null;
  reason: string | null;
  answer: string;
  grounded: boolean;
  citations: RagCitation[];
  retrieved_chunks: RagChunk[];
}

function extractErrorDetail(payload: unknown, fallback: string): string {
  if (!payload || typeof payload !== "object") {
    return fallback;
  }
  const record = payload as Record<string, unknown>;
  const detail = record.detail;
  if (typeof detail === "string" && detail.trim()) {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const messages = detail
      .map((item) => {
        if (item && typeof item === "object") {
          const entry = item as Record<string, unknown>;
          const loc = Array.isArray(entry.loc)
            ? entry.loc.slice(1).join(".")
            : "";
          const msg = typeof entry.msg === "string" ? entry.msg : "";
          return loc && msg ? `${loc}: ${msg}` : msg;
        }
        return typeof item === "string" ? item : "";
      })
      .filter(Boolean);
    if (messages.length > 0) {
      return messages.join("; ");
    }
  }
  if (detail && typeof detail === "object") {
    const detailObj = detail as Record<string, unknown>;
    if (typeof detailObj.message === "string" && detailObj.message.trim()) {
      const errors = detailObj.errors;
      if (errors && typeof errors === "object") {
        const errPairs = Object.entries(errors as Record<string, unknown>)
          .map(([k, v]) => `${k}: ${String(v)}`)
          .join(", ");
        return errPairs
          ? `${detailObj.message} (${errPairs})`
          : detailObj.message;
      }
      return detailObj.message;
    }
  }
  return fallback;
}

function buildKeyHeaders(apiKey?: string): Record<string, string> {
  const trimmed = apiKey?.trim();
  return trimmed ? { "X-Gemini-Api-Key": trimmed } : {};
}

async function apiFetch<T>(
  path: string,
  options: {
    method?: string;
    body?: BodyInit;
    headers?: Record<string, string>;
    json?: unknown;
  } = {}
): Promise<T> {
  const headers: Record<string, string> = { ...(options.headers ?? {}) };
  let body = options.body;

  if (options.json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(options.json);
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: options.method ?? "GET",
      headers,
      body,
      cache: "no-store",
    });
  } catch (err) {
    const msg =
      err instanceof Error
        ? err.message
        : "Unable to reach the Stock Intelligence API.";
    throw new ApiError(`Network error contacting API (${API_BASE}): ${msg}`, 0);
  }

  if (!response.ok) {
    let payload: unknown = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    const message = extractErrorDetail(
      payload,
      `API request failed with status ${response.status}`
    );
    throw new ApiError(message, response.status);
  }

  return (await response.json()) as T;
}

export async function getHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>("/api/v1/health");
}

export async function getAnalysis(
  ticker: string,
  period = "5y"
): Promise<AnalysisResponse> {
  const clean = encodeURIComponent(ticker.trim().toUpperCase());
  const params = new URLSearchParams({ period });
  return apiFetch<AnalysisResponse>(
    `/api/v1/stocks/${clean}/analysis?${params.toString()}`
  );
}

export async function runBacktest(
  ticker: string,
  params: BacktestRequest = {},
  period = "5y"
): Promise<BacktestResponse> {
  const clean = encodeURIComponent(ticker.trim().toUpperCase());
  const query = new URLSearchParams({ period });
  return apiFetch<BacktestResponse>(
    `/api/v1/stocks/${clean}/backtest?${query.toString()}`,
    {
      method: "POST",
      json: params,
    }
  );
}

export async function generateBriefing(
  ticker: string,
  period = "5y",
  apiKey?: string
): Promise<BriefingResponse> {
  const clean = encodeURIComponent(ticker.trim().toUpperCase());
  const query = new URLSearchParams({ period });
  return apiFetch<BriefingResponse>(
    `/api/v1/stocks/${clean}/briefing?${query.toString()}`,
    {
      method: "POST",
      headers: buildKeyHeaders(apiKey),
      json: { period },
    }
  );
}

export async function analyzeNews(
  ticker: string,
  limit = 8,
  period = "5y",
  apiKey?: string
): Promise<NewsResponse> {
  const clean = encodeURIComponent(ticker.trim().toUpperCase());
  const query = new URLSearchParams({ period });
  return apiFetch<NewsResponse>(
    `/api/v1/stocks/${clean}/news?${query.toString()}`,
    {
      method: "POST",
      headers: buildKeyHeaders(apiKey),
      json: { limit },
    }
  );
}

export async function compareStocks(
  tickers: string[],
  start = "2022-01-01"
): Promise<CompareResponse> {
  return apiFetch<CompareResponse>("/api/v1/compare", {
    method: "POST",
    json: { tickers, start },
  });
}

export async function getTrackRecord(
  ticker?: string,
  limit = 100
): Promise<TrackRecordResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (ticker && ticker.trim()) {
    params.set("ticker", ticker.trim().toUpperCase());
  }
  return apiFetch<TrackRecordResponse>(
    `/api/v1/track-record?${params.toString()}`
  );
}

export async function logForecast(
  ticker: string,
  period = "5y"
): Promise<LogForecastResponse> {
  const clean = encodeURIComponent(ticker.trim().toUpperCase());
  const params = new URLSearchParams({ period });
  return apiFetch<LogForecastResponse>(
    `/api/v1/track-record/${clean}/log?${params.toString()}`,
    {
      method: "POST",
    }
  );
}

export async function resolveForecasts(
  ticker: string,
  period = "6mo"
): Promise<ResolveForecastsResponse> {
  const clean = encodeURIComponent(ticker.trim().toUpperCase());
  return apiFetch<ResolveForecastsResponse>(
    `/api/v1/track-record/${clean}/resolve`,
    {
      method: "POST",
      json: { period },
    }
  );
}

export async function uploadFiling(
  ticker: string,
  file: File,
  apiKey?: string
): Promise<RagUploadResponse> {
  const clean = encodeURIComponent(ticker.trim().toUpperCase());
  const formData = new FormData();
  formData.append("file", file);
  return apiFetch<RagUploadResponse>(`/api/v1/rag/${clean}/upload`, {
    method: "POST",
    headers: buildKeyHeaders(apiKey),
    body: formData,
  });
}

export async function listFilings(ticker: string): Promise<RagDocumentsResponse> {
  const clean = encodeURIComponent(ticker.trim().toUpperCase());
  return apiFetch<RagDocumentsResponse>(`/api/v1/rag/${clean}/documents`);
}

export async function askFiling(
  ticker: string,
  docId: string,
  question: string,
  topK = 4,
  apiKey?: string
): Promise<RagAskResponse> {
  const clean = encodeURIComponent(ticker.trim().toUpperCase());
  return apiFetch<RagAskResponse>(`/api/v1/rag/${clean}/ask`, {
    method: "POST",
    headers: buildKeyHeaders(apiKey),
    json: { doc_id: docId, question, top_k: topK },
  });
}
