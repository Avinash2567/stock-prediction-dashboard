"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  Info,
  KeyRound,
  Moon,
  Newspaper,
  Play,
  ShieldCheck,
  Sparkles,
  Sun,
  TrendingUp,
} from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ComparePanel } from "@/components/compare-panel";
import {
  BacktestDrawdownChart,
  BacktestEquityChart,
  CalibrationChart,
  PriceSmaChart,
  ShapGlobalChart,
  ShapLocalChart,
} from "@/components/dashboard-charts";
import { RagPanel } from "@/components/rag-panel";
import { TrackRecordPanel } from "@/components/track-record-panel";
import {
  analyzeNews,
  generateBriefing,
  getAnalysis,
  getHealth,
  runBacktest,
  type AnalysisResponse,
  type BacktestCurveRow,
  type BacktestMetrics,
  type BriefingResponse,
  type HealthResponse,
  type NewsResponse,
} from "@/lib/api";

const PRESET_TICKERS = [
  "AAPL",
  "MSFT",
  "NVDA",
  "RELIANCE.NS",
  "TCS.NS",
  "INFY.NS",
];

const PERIOD_OPTIONS = ["2y", "5y", "10y"];

function fmtNum(value: number | null | undefined, digits = 2): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return value.toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function fmtPct(value: number | null | undefined, digits = 1): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

function fmtSignedPct(value: number | null | undefined, digits = 1): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  const pct = (value * 100).toFixed(digits);
  return value >= 0 ? `+${pct}%` : `${pct}%`;
}

function fmtCurrency(
  value: number | null | undefined,
  symbol = "$",
  digits = 2
): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return `${symbol}${value.toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

export default function StockDashboardPage() {
  const [isDark, setIsDark] = useState(true);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [keyOpen, setKeyOpen] = useState(false);
  const [geminiKey, setGeminiKey] = useState("");

  const [tickerInput, setTickerInput] = useState("AAPL");
  const [period, setPeriod] = useState("5y");
  const [viewMode, setViewMode] = useState<"beginner" | "quant">("beginner");

  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);

  const [briefingLoading, setBriefingLoading] = useState(false);
  const [briefingError, setBriefingError] = useState<string | null>(null);
  const [briefing, setBriefing] = useState<BriefingResponse | null>(null);

  const [newsLoading, setNewsLoading] = useState(false);
  const [newsError, setNewsError] = useState<string | null>(null);
  const [news, setNews] = useState<NewsResponse | null>(null);

  const [costBps, setCostBps] = useState("10");
  const [threshold, setThreshold] = useState("0.50");
  const [initialCapital, setInitialCapital] = useState("10000");
  const [btLoading, setBtLoading] = useState(false);
  const [btError, setBtError] = useState<string | null>(null);
  const [customBacktest, setCustomBacktest] = useState<{
    curve: BacktestCurveRow[];
    metrics: BacktestMetrics;
  } | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", isDark);
  }, [isDark]);

  useEffect(() => {
    let cancelled = false;
    getHealth()
      .then((res) => {
        if (!cancelled) {
          setHealth(res);
          setHealthError(null);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setHealth(null);
          setHealthError(
            err instanceof Error ? err.message : "Backend API offline"
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleAnalyze = useCallback(
    async (overrideTicker?: string, overridePeriod?: string) => {
      const targetTicker = (overrideTicker ?? tickerInput).trim().toUpperCase();
      const targetPeriod = (overridePeriod ?? period).trim() || "5y";
      if (!targetTicker) {
        setAnalysisError("Please enter a valid stock ticker symbol.");
        return;
      }
      setTickerInput(targetTicker);
      setAnalysisLoading(true);
      setAnalysisError(null);
      setBriefing(null);
      setBriefingError(null);
      setNews(null);
      setNewsError(null);
      setBtError(null);
      setCustomBacktest(null);

      try {
        const res = await getAnalysis(targetTicker, targetPeriod);
        setAnalysis(res);
        setInitialCapital(targetTicker.endsWith(".NS") ? "100000" : "10000");
      } catch (err) {
        setAnalysisError(
          err instanceof Error
            ? err.message
            : "Failed to run stock forecast analysis."
        );
      } finally {
        setAnalysisLoading(false);
      }
    },
    [period, tickerInput]
  );

  async function handleGenerateBriefing() {
    if (!analysis) return;
    setBriefingLoading(true);
    setBriefingError(null);
    try {
      const res = await generateBriefing(analysis.ticker, period, geminiKey);
      setBriefing(res);
    } catch (err) {
      setBriefingError(
        err instanceof Error ? err.message : "Failed to generate briefing."
      );
    } finally {
      setBriefingLoading(false);
    }
  }

  async function handleFetchNews() {
    if (!analysis) return;
    setNewsLoading(true);
    setNewsError(null);
    try {
      const res = await analyzeNews(analysis.ticker, 8, period, geminiKey);
      setNews(res);
    } catch (err) {
      setNewsError(
        err instanceof Error ? err.message : "Failed to analyze recent news."
      );
    } finally {
      setNewsLoading(false);
    }
  }

  async function handleRunBacktest() {
    if (!analysis) return;
    const parsedCost = Number(costBps);
    const parsedThreshold = Number(threshold);
    const parsedCapital = Number(initialCapital);
    if (!Number.isFinite(parsedCost) || parsedCost < 0 || parsedCost > 500) {
      setBtError("Cost (bps) must be between 0 and 500.");
      return;
    }
    if (
      !Number.isFinite(parsedThreshold) ||
      parsedThreshold < 0 ||
      parsedThreshold > 1
    ) {
      setBtError("Probability threshold must be between 0.00 and 1.00.");
      return;
    }
    if (!Number.isFinite(parsedCapital) || parsedCapital <= 0) {
      setBtError("Initial capital must be greater than 0.");
      return;
    }

    setBtLoading(true);
    setBtError(null);
    try {
      const res = await runBacktest(
        analysis.ticker,
        {
          cost_bps: parsedCost,
          threshold: parsedThreshold,
          initial_capital: parsedCapital,
        },
        period
      );
      setCustomBacktest({ curve: res.curve, metrics: res.metrics });
    } catch (err) {
      setBtError(
        err instanceof Error ? err.message : "Failed to run backtest."
      );
    } finally {
      setBtLoading(false);
    }
  }

  const currencySymbol = analysis?.beginner_summary.currency_symbol ?? "$";
  const activeBacktest = customBacktest ?? analysis?.default_backtest ?? null;
  const accuracy = analysis?.direction.metrics?.Accuracy ?? null;

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b bg-card/60 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-4 sm:px-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <div className="flex size-9 items-center justify-center rounded-lg bg-sky-500/15 text-sky-500">
                <TrendingUp className="size-5" />
              </div>
              <div>
                <h1 className="text-lg font-semibold tracking-tight">
                  Stock Intelligence
                </h1>
                <p className="text-xs text-muted-foreground">
                  Leakage-aware next-session ML forecast &amp; research workspace
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {health ? (
                <>
                  <Badge
                    variant="secondary"
                    className="gap-1 bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                  >
                    <Activity className="size-3" />
                    API v{health.version}
                  </Badge>
                  <Badge
                    variant={health.db_connected ? "secondary" : "outline"}
                  >
                    DB: {health.db_connected ? "Connected" : "Offline"}
                  </Badge>
                  <Badge
                    variant={health.gemini_key_env_set ? "secondary" : "outline"}
                  >
                    Env Key: {health.gemini_key_env_set ? "Set" : "Unset"}
                  </Badge>
                </>
              ) : (
                <Badge variant={healthError ? "destructive" : "outline"}>
                  {healthError ? "API Unreachable" : "Checking API..."}
                </Badge>
              )}

              <Badge variant="outline" className="gap-1 text-amber-600 dark:text-amber-400">
                <ShieldCheck className="size-3" />
                Educational Only · Not Financial Advice
              </Badge>

              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => setKeyOpen((prev) => !prev)}
              >
                <KeyRound className="size-3.5" />
                Gemini Key
                {keyOpen ? (
                  <ChevronUp className="size-3.5" />
                ) : (
                  <ChevronDown className="size-3.5" />
                )}
              </Button>

              <Button
                type="button"
                variant="outline"
                size="icon-sm"
                aria-label="Toggle color theme"
                onClick={() => setIsDark((prev) => !prev)}
              >
                {isDark ? <Sun className="size-4" /> : <Moon className="size-4" />}
              </Button>
            </div>
          </div>

          {keyOpen && (
            <div className="flex flex-wrap items-center gap-3 rounded-lg border bg-muted/40 p-3">
              <div className="flex-1 min-w-60 space-y-1">
                <label
                  htmlFor="gemini-key-input"
                  className="text-xs font-medium text-muted-foreground"
                >
                  Optional Gemini API Key (session state only — never stored in localStorage)
                </label>
                <Input
                  id="gemini-key-input"
                  type="password"
                  value={geminiKey}
                  onChange={(e) => setGeminiKey(e.target.value)}
                  placeholder="AIza... (leave blank to use server env or offline fallbacks)"
                />
              </div>
              {geminiKey && (
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  onClick={() => setGeminiKey("")}
                >
                  Clear Key
                </Button>
              )}
            </div>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
        <Card>
          <CardContent className="space-y-4 pt-4">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div className="flex flex-wrap items-end gap-3">
                <div className="space-y-1">
                  <label
                    htmlFor="ticker-input"
                    className="text-xs font-medium text-muted-foreground"
                  >
                    Ticker Symbol
                  </label>
                  <Input
                    id="ticker-input"
                    value={tickerInput}
                    onChange={(e) => setTickerInput(e.target.value.toUpperCase())}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        void handleAnalyze();
                      }
                    }}
                    placeholder="e.g. AAPL or RELIANCE.NS"
                    className="w-44 font-mono"
                  />
                </div>

                <div className="space-y-1">
                  <span className="block text-xs font-medium text-muted-foreground">
                    History Window
                  </span>
                  <Select value={period} onValueChange={setPeriod}>
                    <SelectTrigger className="w-28">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {PERIOD_OPTIONS.map((p) => (
                        <SelectItem key={p} value={p}>
                          {p}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <Button
                  type="button"
                  onClick={() => void handleAnalyze()}
                  disabled={analysisLoading}
                >
                  <Play className="size-3.5" />
                  {analysisLoading ? "Training Models..." : "Analyze"}
                </Button>
              </div>

              <div className="flex items-center gap-1 rounded-lg border bg-muted/50 p-1">
                <Button
                  type="button"
                  size="sm"
                  variant={viewMode === "beginner" ? "default" : "ghost"}
                  onClick={() => setViewMode("beginner")}
                >
                  Beginner Mode
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant={viewMode === "quant" ? "default" : "ghost"}
                  onClick={() => setViewMode("quant")}
                >
                  Quant Mode
                </Button>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 text-xs text-muted-foreground">Presets:</span>
              {PRESET_TICKERS.map((sym) => (
                <Button
                  key={sym}
                  type="button"
                  size="xs"
                  variant={
                    tickerInput.trim().toUpperCase() === sym
                      ? "secondary"
                      : "outline"
                  }
                  onClick={() => {
                    setTickerInput(sym);
                    void handleAnalyze(sym, period);
                  }}
                >
                  {sym}
                </Button>
              ))}
            </div>
          </CardContent>
        </Card>

        {analysisError && (
          <Alert variant="destructive">
            <AlertCircle className="size-4" />
            <AlertTitle>Analysis Failed</AlertTitle>
            <AlertDescription>{analysisError}</AlertDescription>
          </Alert>
        )}

        {analysisLoading && (
          <div className="space-y-4">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {Array.from({ length: 4 }).map((_, idx) => (
                <Skeleton key={idx} className="h-28 w-full rounded-xl" />
              ))}
            </div>
            <Skeleton className="h-[340px] w-full rounded-xl" />
          </div>
        )}

        {!analysisLoading && !analysis && (
          <Card className="border-dashed">
            <CardContent className="flex flex-col items-center justify-center gap-4 py-14 text-center">
              <TrendingUp className="size-10 text-sky-500/80" />
              <div className="max-w-lg space-y-1.5">
                <h2 className="text-lg font-semibold">
                  Select a ticker to run leakage-aware forecasting
                </h2>
                <p className="text-sm text-muted-foreground">
                  Choose a preset or enter any Yahoo Finance symbol above and click{" "}
                  <strong>Analyze</strong> to train time-ordered classifiers, compute SHAP
                  attributions, and unlock backtesting, AI briefings, news cross-checks, and filing
                  Q&amp;A.
                </p>
              </div>
              <Button
                type="button"
                onClick={() => void handleAnalyze(tickerInput || "AAPL", period)}
              >
                <Play className="size-3.5" />
                Analyze {tickerInput.trim().toUpperCase() || "AAPL"}
              </Button>
            </CardContent>
          </Card>
        )}

        {!analysisLoading && analysis && (
          <div className="space-y-6">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <Card size="sm">
                <CardHeader>
                  <CardDescription>Most Recent Close ({analysis.ticker})</CardDescription>
                  <CardTitle className="text-2xl font-semibold">
                    {fmtCurrency(analysis.last_close, currencySymbol)}
                  </CardTitle>
                </CardHeader>
                <CardContent className="text-xs text-muted-foreground">
                  As of {analysis.as_of_date ?? "—"}
                </CardContent>
              </Card>

              <Card size="sm">
                <CardHeader>
                  <CardDescription>Forecast Next-Session Close</CardDescription>
                  <CardTitle className="flex items-baseline gap-2 text-2xl font-semibold">
                    <span>
                      {fmtCurrency(analysis.forecast.next_close, currencySymbol)}
                    </span>
                    <span
                      className={
                        (analysis.forecast.predicted_return ?? 0) >= 0
                          ? "text-sm font-medium text-emerald-500"
                          : "text-sm font-medium text-rose-500"
                      }
                    >
                      {fmtSignedPct(analysis.forecast.predicted_return, 2)}
                    </span>
                  </CardTitle>
                </CardHeader>
                <CardContent className="text-xs text-muted-foreground">
                  Regressor: {analysis.regression.winner ?? "—"}
                </CardContent>
              </Card>

              <Card size="sm">
                <CardHeader>
                  <CardDescription>Probability of UP</CardDescription>
                  <CardTitle className="text-2xl font-semibold">
                    {fmtPct(analysis.forecast.probability_up, 1)}
                  </CardTitle>
                </CardHeader>
                <CardContent className="text-xs text-muted-foreground">
                  Classifier: {analysis.direction.winner ?? "—"}
                </CardContent>
              </Card>

              <Card size="sm">
                <CardHeader>
                  <CardDescription>Held-Out Test Accuracy</CardDescription>
                  <CardTitle className="text-2xl font-semibold">
                    {fmtPct(accuracy, 1)}
                  </CardTitle>
                </CardHeader>
                <CardContent className="text-xs text-muted-foreground">
                  Compared against a 50.0% coin flip
                </CardContent>
              </Card>
            </div>

            {viewMode === "beginner" ? (
              <div className="space-y-6">
                <div className="grid gap-4 md:grid-cols-3">
                  <Card>
                    <CardHeader>
                      <CardDescription>Direction Bias</CardDescription>
                      <CardTitle className="flex items-center justify-between text-2xl">
                        <span>{fmtPct(analysis.beginner_summary.prob_up, 0)} UP</span>
                        <Badge variant="secondary">
                          {analysis.beginner_summary.edge_strength} Edge
                        </Badge>
                      </CardTitle>
                    </CardHeader>
                    <CardContent className="text-xs text-muted-foreground">
                      {analysis.beginner_summary.direction_label}
                    </CardContent>
                  </Card>

                  <Card>
                    <CardHeader>
                      <CardDescription>Risk Meter</CardDescription>
                      <CardTitle className="flex items-center justify-between text-2xl">
                        <span>{analysis.beginner_summary.risk_level}</span>
                        <Badge variant="outline">
                          {fmtPct(analysis.beginner_summary.annualized_vol, 0)}/yr
                        </Badge>
                      </CardTitle>
                    </CardHeader>
                    <CardContent className="text-xs text-muted-foreground">
                      Rough month (5th pct):{" "}
                      {fmtPct(analysis.beginner_summary.rough_month_drop_pct, 1)} (~
                      {fmtCurrency(
                        analysis.beginner_summary.rough_month_loss_amt,
                        currencySymbol,
                        0
                      )}{" "}
                      on{" "}
                      {fmtCurrency(
                        analysis.beginner_summary.base_amount,
                        currencySymbol,
                        0
                      )}
                      )
                    </CardContent>
                  </Card>

                  <Card>
                    <CardHeader>
                      <CardDescription>Market Mood (Regime)</CardDescription>
                      <CardTitle className="text-2xl">
                        {analysis.beginner_summary.regime}
                      </CardTitle>
                    </CardHeader>
                    <CardContent className="text-xs text-muted-foreground">
                      {analysis.beginner_summary.regime_note}
                    </CardContent>
                  </Card>
                </div>

                <div className="space-y-3">
                  <h2 className="text-base font-semibold">
                    Why the model leans this way (Top SHAP Drivers)
                  </h2>
                  {analysis.beginner_summary.top_drivers.length === 0 ? (
                    <Card className="border-dashed">
                      <CardContent className="py-6 text-sm text-muted-foreground">
                        Plain-English feature drivers are unavailable for this fit.
                      </CardContent>
                    </Card>
                  ) : (
                    <div className="grid gap-4 md:grid-cols-3">
                      {analysis.beginner_summary.top_drivers.map((drv) => {
                        const isUp = drv.effect === "pushes UP";
                        return (
                          <Card key={drv.feature} size="sm">
                            <CardHeader>
                              <div className="flex items-center justify-between gap-2">
                                <CardTitle className="text-sm">{drv.label}</CardTitle>
                                <Badge
                                  className={
                                    isUp
                                      ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                                      : "bg-rose-500/15 text-rose-600 dark:text-rose-400"
                                  }
                                >
                                  {isUp ? (
                                    <ArrowUpRight className="size-3" />
                                  ) : (
                                    <ArrowDownRight className="size-3" />
                                  )}
                                  {drv.effect}
                                </Badge>
                              </div>
                            </CardHeader>
                            <CardContent className="text-xs leading-relaxed text-muted-foreground">
                              {drv.analogy}
                            </CardContent>
                          </Card>
                        );
                      })}
                    </div>
                  )}
                </div>

                <Alert>
                  <Info className="size-4" />
                  <AlertTitle>Model Honesty Check</AlertTitle>
                  <AlertDescription>
                    {analysis.beginner_summary.honesty_note}
                  </AlertDescription>
                </Alert>

                <div className="grid gap-4 lg:grid-cols-2">
                  <Card>
                    <CardHeader className="flex flex-row items-start justify-between gap-3">
                      <div>
                        <CardTitle className="flex items-center gap-2">
                          <Sparkles className="size-4 text-sky-500" />
                          AI Plain-English Briefing
                        </CardTitle>
                        <CardDescription>
                          Uses Gemini if a key is available, or a deterministic offline briefing.
                        </CardDescription>
                      </div>
                      <Button
                        type="button"
                        size="sm"
                        onClick={() => void handleGenerateBriefing()}
                        disabled={briefingLoading}
                      >
                        {briefingLoading
                          ? "Generating..."
                          : briefing
                            ? "Refresh Briefing"
                            : "Generate Briefing"}
                      </Button>
                    </CardHeader>
                    <CardContent className="space-y-4">
                      {briefingError && (
                        <Alert variant="destructive">
                          <AlertCircle className="size-4" />
                          <AlertTitle>Briefing Error</AlertTitle>
                          <AlertDescription>{briefingError}</AlertDescription>
                        </Alert>
                      )}
                      {briefingLoading && (
                        <div className="space-y-2">
                          <Skeleton className="h-5 w-3/4" />
                          <Skeleton className="h-16 w-full" />
                        </div>
                      )}
                      {!briefingLoading && !briefing && !briefingError && (
                        <p className="text-sm text-muted-foreground">
                          Click <strong>Generate Briefing</strong> to translate current model
                          metrics and risks into plain English.
                        </p>
                      )}
                      {!briefingLoading && briefing && (
                        <div className="space-y-4">
                          <div className="flex flex-wrap items-center gap-2">
                            <Badge variant="secondary">
                              {briefing.source === "gemini"
                                ? `Gemini · ${briefing.model ?? ""}`
                                : "Deterministic Fallback"}
                            </Badge>
                            <Badge variant="outline">
                              Edge: {briefing.briefing.edge_label}
                            </Badge>
                          </div>
                          {briefing.reason && (
                            <p className="text-xs text-muted-foreground">
                              Note: {briefing.reason}
                            </p>
                          )}
                          <p className="font-medium leading-snug">
                            {briefing.briefing.headline}
                          </p>
                          <p className="text-sm leading-relaxed text-muted-foreground">
                            {briefing.briefing.plain_english_summary}
                          </p>
                          <Separator />
                          <div className="grid gap-4 sm:grid-cols-3">
                            <div className="space-y-1.5">
                              <p className="text-xs font-semibold text-emerald-500">
                                Factors Leaning UP
                              </p>
                              <ul className="space-y-1 text-xs text-muted-foreground">
                                {briefing.briefing.bull_points.map((pt, i) => (
                                  <li key={i}>• {pt}</li>
                                ))}
                              </ul>
                            </div>
                            <div className="space-y-1.5">
                              <p className="text-xs font-semibold text-rose-500">
                                Risk Warnings
                              </p>
                              <ul className="space-y-1 text-xs text-muted-foreground">
                                {briefing.briefing.risk_warnings.map((pt, i) => (
                                  <li key={i}>• {pt}</li>
                                ))}
                              </ul>
                            </div>
                            <div className="space-y-1.5">
                              <p className="text-xs font-semibold text-sky-500">
                                What to Check Next
                              </p>
                              <ul className="space-y-1 text-xs text-muted-foreground">
                                {briefing.briefing.what_to_check_next.map((pt, i) => (
                                  <li key={i}>• {pt}</li>
                                ))}
                              </ul>
                            </div>
                          </div>
                        </div>
                      )}
                    </CardContent>
                  </Card>

                  <Card>
                    <CardHeader className="flex flex-row items-start justify-between gap-3">
                      <div>
                        <CardTitle className="flex items-center gap-2">
                          <Newspaper className="size-4 text-sky-500" />
                          Recent News &amp; Signal Conflict Check
                        </CardTitle>
                        <CardDescription>
                          Cross-check Yahoo Finance headlines against the quantitative price signal.
                        </CardDescription>
                      </div>
                      <Button
                        type="button"
                        size="sm"
                        onClick={() => void handleFetchNews()}
                        disabled={newsLoading}
                      >
                        {newsLoading
                          ? "Analyzing..."
                          : news
                            ? "Refresh News"
                            : "Fetch & Analyze News"}
                      </Button>
                    </CardHeader>
                    <CardContent className="space-y-4">
                      {newsError && (
                        <Alert variant="destructive">
                          <AlertCircle className="size-4" />
                          <AlertTitle>News Error</AlertTitle>
                          <AlertDescription>{newsError}</AlertDescription>
                        </Alert>
                      )}
                      {newsLoading && (
                        <div className="space-y-2">
                          <Skeleton className="h-12 w-full" />
                          <Skeleton className="h-24 w-full" />
                        </div>
                      )}
                      {!newsLoading && !news && !newsError && (
                        <p className="text-sm text-muted-foreground">
                          Click <strong>Fetch &amp; Analyze News</strong> to score recent headlines
                          and detect conflicts with the model&apos;s direction lean.
                        </p>
                      )}
                      {!newsLoading && news && (
                        <div className="space-y-3">
                          {news.fetch_error && (
                            <Alert>
                              <Info className="size-4" />
                              <AlertTitle>Headline Lookup Note</AlertTitle>
                              <AlertDescription>{news.fetch_error}</AlertDescription>
                            </Alert>
                          )}
                          <Alert>
                            {news.conflict.severity === "warning" ? (
                              <AlertTriangle className="size-4 text-amber-500" />
                            ) : (
                              <Info className="size-4 text-sky-500" />
                            )}
                            <AlertTitle>{news.conflict.status}</AlertTitle>
                            <AlertDescription>{news.conflict.message}</AlertDescription>
                          </Alert>

                          <div className="flex flex-wrap items-center gap-2 text-xs">
                            <Badge variant="secondary">
                              {news.source === "gemini"
                                ? `Gemini · ${news.model ?? ""}`
                                : news.source === "keyword_fallback"
                                  ? "Keyword Fallback"
                                  : "No News"}
                            </Badge>
                            <Badge variant="outline">
                              {news.aggregate.label} ({news.aggregate.positive}+ /{" "}
                              {news.aggregate.neutral}= / {news.aggregate.negative}-)
                            </Badge>
                          </div>

                          <p className="text-sm text-muted-foreground">
                            {news.overall_summary}
                          </p>

                          {news.items.length > 0 && (
                            <ul className="space-y-2.5 border-t pt-3">
                              {news.items.map((item, idx) => (
                                <li
                                  key={`${item.title}-${idx}`}
                                  className="space-y-1 text-xs"
                                >
                                  <div className="flex flex-wrap items-center gap-1.5">
                                    <Badge
                                      className={
                                        item.sentiment === "positive"
                                          ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                                          : item.sentiment === "negative"
                                            ? "bg-rose-500/15 text-rose-600 dark:text-rose-400"
                                            : ""
                                      }
                                      variant={
                                        item.sentiment === "neutral"
                                          ? "outline"
                                          : "secondary"
                                      }
                                    >
                                      {item.sentiment}
                                    </Badge>
                                    <span className="text-muted-foreground">
                                      {[item.pub_date, item.publisher, item.event_type]
                                        .filter(Boolean)
                                        .join(" · ")}
                                    </span>
                                  </div>
                                  {item.url ? (
                                    <a
                                      href={item.url}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      className="inline-flex items-center gap-1 text-sm font-medium hover:underline"
                                    >
                                      {item.title}
                                      <ExternalLink className="size-3 shrink-0" />
                                    </a>
                                  ) : (
                                    <p className="text-sm font-medium">{item.title}</p>
                                  )}
                                  {item.one_line_impact && (
                                    <p className="text-muted-foreground">
                                      {item.one_line_impact}
                                    </p>
                                  )}
                                </li>
                              ))}
                            </ul>
                          )}
                        </div>
                      )}
                    </CardContent>
                  </Card>
                </div>

                <Tabs defaultValue="simple-chart">
                  <TabsList className="flex-wrap">
                    <TabsTrigger value="simple-chart">Simple Chart</TabsTrigger>
                    <TabsTrigger value="what-if">What If I Invested?</TabsTrigger>
                    <TabsTrigger value="compare">Compare Stocks</TabsTrigger>
                    <TabsTrigger value="rag">Filing Q&amp;A</TabsTrigger>
                  </TabsList>

                  <TabsContent value="simple-chart" className="pt-3">
                    <Card>
                      <CardHeader>
                        <CardTitle>Closing Price &amp; Moving Averages (Last 180 Sessions)</CardTitle>
                        <CardDescription>
                          Compare recent daily closes against 20-day and 50-day trend lines.
                        </CardDescription>
                      </CardHeader>
                      <CardContent>
                        <PriceSmaChart
                          data={analysis.price_history}
                          currencySymbol={currencySymbol}
                        />
                      </CardContent>
                    </Card>
                  </TabsContent>

                  <TabsContent value="what-if" className="pt-3">
                    <Card>
                      <CardHeader>
                        <CardTitle>What If I Invested? (Held-Out Test Simulation)</CardTitle>
                        <CardDescription>
                          Academic long/cash simulation on untouched test sessions after trading
                          fees. Past simulations do not guarantee future results.
                        </CardDescription>
                      </CardHeader>
                      <CardContent className="space-y-4">
                        <div className="flex flex-wrap items-end gap-3">
                          <div className="space-y-1">
                            <label
                              htmlFor="beg-capital"
                              className="text-xs text-muted-foreground"
                            >
                              Starting capital ({currencySymbol})
                            </label>
                            <Input
                              id="beg-capital"
                              type="number"
                              min={100}
                              step={1000}
                              value={initialCapital}
                              onChange={(e) => setInitialCapital(e.target.value)}
                              className="w-36"
                            />
                          </div>
                          <div className="space-y-1">
                            <span className="block text-xs text-muted-foreground">
                              Trading fee preset
                            </span>
                            <Select value={costBps} onValueChange={setCostBps}>
                              <SelectTrigger className="w-56">
                                <SelectValue />
                              </SelectTrigger>
                              <SelectContent>
                                <SelectItem value="0">Zero fee (0 bps)</SelectItem>
                                <SelectItem value="10">Low-cost broker (10 bps)</SelectItem>
                                <SelectItem value="25">
                                  Retail fee + slippage (25 bps)
                                </SelectItem>
                              </SelectContent>
                            </Select>
                          </div>
                          <Button
                            type="button"
                            onClick={() => void handleRunBacktest()}
                            disabled={btLoading}
                          >
                            {btLoading ? "Simulating..." : "Run Simulation"}
                          </Button>
                        </div>

                        {btError && (
                          <Alert variant="destructive">
                            <AlertCircle className="size-4" />
                            <AlertTitle>Simulation Error</AlertTitle>
                            <AlertDescription>{btError}</AlertDescription>
                          </Alert>
                        )}

                        {activeBacktest && (
                          <>
                            <div className="grid gap-3 sm:grid-cols-3">
                              <Card size="sm">
                                <CardHeader>
                                  <CardDescription>Strategy Ending Value</CardDescription>
                                  <CardTitle className="text-xl">
                                    {fmtCurrency(
                                      activeBacktest.metrics.final_capital,
                                      currencySymbol,
                                      0
                                    )}
                                  </CardTitle>
                                </CardHeader>
                                <CardContent className="text-xs text-muted-foreground">
                                  Return: {fmtSignedPct(activeBacktest.metrics.total_return)}
                                </CardContent>
                              </Card>
                              <Card size="sm">
                                <CardHeader>
                                  <CardDescription>Buy &amp; Hold Ending Value</CardDescription>
                                  <CardTitle className="text-xl">
                                    {fmtCurrency(
                                      activeBacktest.metrics.bh_final_capital,
                                      currencySymbol,
                                      0
                                    )}
                                  </CardTitle>
                                </CardHeader>
                                <CardContent className="text-xs text-muted-foreground">
                                  Return: {fmtSignedPct(activeBacktest.metrics.bh_return)}
                                </CardContent>
                              </Card>
                              <Card size="sm">
                                <CardHeader>
                                  <CardDescription>Worst Drop Along the Way</CardDescription>
                                  <CardTitle className="text-xl">
                                    {fmtPct(activeBacktest.metrics.max_drawdown)}
                                  </CardTitle>
                                </CardHeader>
                                <CardContent className="text-xs text-muted-foreground">
                                  {activeBacktest.metrics.n_trades ?? 0} trades executed
                                </CardContent>
                              </Card>
                            </div>
                            <BacktestEquityChart
                              data={activeBacktest.curve}
                              currencySymbol={currencySymbol}
                            />
                          </>
                        )}
                      </CardContent>
                    </Card>
                  </TabsContent>

                  <TabsContent value="compare" className="pt-3">
                    <ComparePanel defaultTicker={analysis.ticker} />
                  </TabsContent>

                  <TabsContent value="rag" className="pt-3">
                    <RagPanel ticker={analysis.ticker} apiKey={geminiKey} />
                  </TabsContent>
                </Tabs>
              </div>
            ) : (
              <Tabs defaultValue="overview">
                <TabsList className="flex-wrap">
                  <TabsTrigger value="overview">Overview</TabsTrigger>
                  <TabsTrigger value="models-shap">Models &amp; SHAP</TabsTrigger>
                  <TabsTrigger value="backtesting">Backtesting</TabsTrigger>
                  <TabsTrigger value="compare">Compare</TabsTrigger>
                  <TabsTrigger value="track-record">Track Record</TabsTrigger>
                  <TabsTrigger value="rag">Filing Q&amp;A</TabsTrigger>
                </TabsList>

                <TabsContent value="overview" className="space-y-4 pt-3">
                  <Card>
                    <CardHeader>
                      <CardTitle>
                        Price &amp; Moving Averages ({analysis.ticker}, Last 180 Sessions)
                      </CardTitle>
                    </CardHeader>
                    <CardContent>
                      <PriceSmaChart
                        data={analysis.price_history}
                        currencySymbol={currencySymbol}
                      />
                    </CardContent>
                  </Card>

                  <Card>
                    <CardHeader>
                      <CardTitle>Recent OHLCV Sessions (Last 15)</CardTitle>
                    </CardHeader>
                    <CardContent>
                      <Table>
                        <TableHeader>
                          <TableRow>
                            <TableHead>Date</TableHead>
                            <TableHead className="text-right">Open</TableHead>
                            <TableHead className="text-right">High</TableHead>
                            <TableHead className="text-right">Low</TableHead>
                            <TableHead className="text-right">Close</TableHead>
                            <TableHead className="text-right">Volume</TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody>
                          {analysis.price_history
                            .slice(-15)
                            .reverse()
                            .map((row) => (
                              <TableRow key={row.date}>
                                <TableCell className="font-mono text-xs">
                                  {row.date}
                                </TableCell>
                                <TableCell className="text-right">
                                  {fmtNum(row.Open)}
                                </TableCell>
                                <TableCell className="text-right">
                                  {fmtNum(row.High)}
                                </TableCell>
                                <TableCell className="text-right">
                                  {fmtNum(row.Low)}
                                </TableCell>
                                <TableCell className="text-right font-medium">
                                  {fmtNum(row.Close)}
                                </TableCell>
                                <TableCell className="text-right font-mono text-xs">
                                  {typeof row.Volume === "number"
                                    ? row.Volume.toLocaleString()
                                    : "—"}
                                </TableCell>
                              </TableRow>
                            ))}
                        </TableBody>
                      </Table>
                    </CardContent>
                  </Card>
                </TabsContent>

                <TabsContent value="models-shap" className="space-y-4 pt-3">
                  <div className="grid gap-4 lg:grid-cols-2">
                    <Card>
                      <CardHeader>
                        <CardTitle>Classification Model Comparison</CardTitle>
                        <CardDescription>
                          Winner selected by validation accuracy:{" "}
                          <strong>{analysis.direction.winner ?? "—"}</strong>
                        </CardDescription>
                      </CardHeader>
                      <CardContent>
                        <Table>
                          <TableHeader>
                            <TableRow>
                              <TableHead>Model</TableHead>
                              <TableHead className="text-right">Val Acc</TableHead>
                              <TableHead className="text-right">Test Acc</TableHead>
                              <TableHead className="text-right">Test F1</TableHead>
                              <TableHead className="text-right">Test Brier</TableHead>
                            </TableRow>
                          </TableHeader>
                          <TableBody>
                            {analysis.direction.scores.map((row) => (
                              <TableRow key={row.Model}>
                                <TableCell className="font-medium">
                                  {row.Model}
                                  {row.Model === analysis.direction.winner && (
                                    <Badge variant="secondary" className="ml-2">
                                      Selected
                                    </Badge>
                                  )}
                                </TableCell>
                                <TableCell className="text-right">
                                  {fmtPct(row["Validation accuracy"])}
                                </TableCell>
                                <TableCell className="text-right">
                                  {fmtPct(row["Test accuracy"])}
                                </TableCell>
                                <TableCell className="text-right">
                                  {fmtPct(row["Test F1"])}
                                </TableCell>
                                <TableCell className="text-right font-mono text-xs">
                                  {fmtNum(row["Test Brier"], 4)}
                                </TableCell>
                              </TableRow>
                            ))}
                          </TableBody>
                        </Table>
                      </CardContent>
                    </Card>

                    <Card>
                      <CardHeader>
                        <CardTitle>Walk-Forward CV (5 Expanding Folds, 1-Day Gap)</CardTitle>
                        <CardDescription>
                          Expanding-window validation across multiple historical regimes.
                        </CardDescription>
                      </CardHeader>
                      <CardContent>
                        <Table>
                          <TableHeader>
                            <TableRow>
                              <TableHead>Model</TableHead>
                              <TableHead className="text-right">Folds</TableHead>
                              <TableHead className="text-right">Mean Acc</TableHead>
                              <TableHead className="text-right">Min / Max</TableHead>
                              <TableHead className="text-right">Mean Brier</TableHead>
                            </TableRow>
                          </TableHeader>
                          <TableBody>
                            {analysis.walk_forward.map((row) => (
                              <TableRow key={row.Model}>
                                <TableCell className="font-medium">{row.Model}</TableCell>
                                <TableCell className="text-right">
                                  {row.Folds ?? "—"}
                                </TableCell>
                                <TableCell className="text-right">
                                  {fmtPct(row["Mean Accuracy"])}
                                </TableCell>
                                <TableCell className="text-right text-xs text-muted-foreground">
                                  {fmtPct(row["Min Accuracy"])} /{" "}
                                  {fmtPct(row["Max Accuracy"])}
                                </TableCell>
                                <TableCell className="text-right font-mono text-xs">
                                  {fmtNum(row["Mean Brier"], 4)}
                                </TableCell>
                              </TableRow>
                            ))}
                          </TableBody>
                        </Table>
                      </CardContent>
                    </Card>
                  </div>

                  <div className="grid gap-4 lg:grid-cols-2">
                    <Card>
                      <CardHeader>
                        <CardTitle>Regression Benchmark (Next-Session Close)</CardTitle>
                        <CardDescription>
                          Winner by validation MAE:{" "}
                          <strong>{analysis.regression.winner ?? "—"}</strong>
                        </CardDescription>
                      </CardHeader>
                      <CardContent>
                        <Table>
                          <TableHeader>
                            <TableRow>
                              <TableHead>Model</TableHead>
                              <TableHead className="text-right">Val MAE</TableHead>
                              <TableHead className="text-right">Test MAE</TableHead>
                              <TableHead className="text-right">Test RMSE</TableHead>
                              <TableHead className="text-right">Test R²</TableHead>
                            </TableRow>
                          </TableHeader>
                          <TableBody>
                            {analysis.regression.scores.map((row) => (
                              <TableRow key={row.Model}>
                                <TableCell className="font-medium">
                                  {row.Model}
                                  {row.Model === analysis.regression.winner && (
                                    <Badge variant="secondary" className="ml-2">
                                      Selected
                                    </Badge>
                                  )}
                                </TableCell>
                                <TableCell className="text-right">
                                  {fmtNum(row["Validation MAE"], 3)}
                                </TableCell>
                                <TableCell className="text-right">
                                  {fmtNum(row["Test MAE"], 3)}
                                </TableCell>
                                <TableCell className="text-right">
                                  {fmtNum(row["Test RMSE"], 3)}
                                </TableCell>
                                <TableCell className="text-right">
                                  {fmtNum(
                                    typeof row["Test R²"] === "number"
                                      ? row["Test R²"]
                                      : null,
                                    3
                                  )}
                                </TableCell>
                              </TableRow>
                            ))}
                          </TableBody>
                        </Table>
                      </CardContent>
                    </Card>

                    <Card>
                      <CardHeader>
                        <CardTitle>Selected Classifier Scorecard &amp; Confusion Matrix</CardTitle>
                        <CardDescription>
                          Held-out test classification performance for{" "}
                          {analysis.direction.winner ?? "winner"}.
                        </CardDescription>
                      </CardHeader>
                      <CardContent className="space-y-4">
                        <div className="grid grid-cols-5 gap-2 text-center">
                          {(
                            [
                              "Accuracy",
                              "Balanced_Accuracy",
                              "Precision",
                              "Recall",
                              "F1",
                            ] as const
                          ).map((metricKey) => (
                            <div
                              key={metricKey}
                              className="rounded-lg border bg-muted/30 p-2"
                            >
                              <p className="text-[11px] text-muted-foreground">
                                {metricKey.replace("_", " ")}
                              </p>
                              <p className="text-sm font-semibold">
                                {fmtPct(analysis.direction.metrics?.[metricKey])}
                              </p>
                            </div>
                          ))}
                        </div>

                        {analysis.direction.confusion?.length === 2 && (
                          <Table>
                            <TableHeader>
                              <TableRow>
                                <TableHead>Actual \ Predicted</TableHead>
                                <TableHead className="text-center">Pred DOWN</TableHead>
                                <TableHead className="text-center">Pred UP</TableHead>
                              </TableRow>
                            </TableHeader>
                            <TableBody>
                              <TableRow>
                                <TableCell className="font-medium">Actual DOWN</TableCell>
                                <TableCell className="text-center font-mono">
                                  {analysis.direction.confusion[0]?.[0] ?? 0}
                                </TableCell>
                                <TableCell className="text-center font-mono">
                                  {analysis.direction.confusion[0]?.[1] ?? 0}
                                </TableCell>
                              </TableRow>
                              <TableRow>
                                <TableCell className="font-medium">Actual UP</TableCell>
                                <TableCell className="text-center font-mono">
                                  {analysis.direction.confusion[1]?.[0] ?? 0}
                                </TableCell>
                                <TableCell className="text-center font-mono">
                                  {analysis.direction.confusion[1]?.[1] ?? 0}
                                </TableCell>
                              </TableRow>
                            </TableBody>
                          </Table>
                        )}
                      </CardContent>
                    </Card>
                  </div>

                  <div className="grid gap-4 lg:grid-cols-2">
                    <Card>
                      <CardHeader>
                        <CardTitle>
                          Local SHAP Drivers (Latest Session ·{" "}
                          {analysis.shap?.output_space ?? "unavailable"})
                        </CardTitle>
                        <CardDescription>
                          Green pushes forecast UP; red pushes DOWN. Base value:{" "}
                          {fmtNum(analysis.shap?.base_value, 4)}.
                        </CardDescription>
                      </CardHeader>
                      <CardContent>
                        <ShapLocalChart
                          data={analysis.shap?.local ?? []}
                          outputSpace={analysis.shap?.output_space}
                        />
                      </CardContent>
                    </Card>

                    <Card>
                      <CardHeader>
                        <CardTitle>Global Feature Importance (Mean |SHAP|)</CardTitle>
                        <CardDescription>
                          Top 10 features driving model predictions across historical samples.
                        </CardDescription>
                      </CardHeader>
                      <CardContent>
                        <ShapGlobalChart data={analysis.shap?.global ?? []} />
                      </CardContent>
                    </Card>
                  </div>

                  <Card>
                    <CardHeader>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <CardTitle>Probability Calibration &amp; Reliability Diagram</CardTitle>
                          <CardDescription>
                            {analysis.calibration
                              ? `Method: ${analysis.calibration.method}`
                              : "Calibration unavailable for single-class splits."}
                          </CardDescription>
                        </div>
                        {analysis.calibration && (
                          <div className="flex flex-wrap gap-2">
                            <Badge variant="outline">
                              Raw Brier:{" "}
                              {fmtNum(analysis.calibration.raw_test_brier, 4)}
                            </Badge>
                            <Badge variant="secondary">
                              Calibrated Brier:{" "}
                              {fmtNum(analysis.calibration.cal_test_brier, 4)}
                            </Badge>
                          </div>
                        )}
                      </div>
                    </CardHeader>
                    <CardContent>
                      <CalibrationChart calibration={analysis.calibration} />
                    </CardContent>
                  </Card>
                </TabsContent>

                <TabsContent value="backtesting" className="space-y-4 pt-3">
                  <Card>
                    <CardHeader>
                      <CardTitle>Long / Cash Strategy Simulation (Held-Out Test Window)</CardTitle>
                      <CardDescription>
                        Enter a long position when predicted P(UP) &ge; threshold; stay in cash
                        otherwise.
                      </CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-4">
                      <div className="flex flex-wrap items-end gap-3">
                        <div className="space-y-1">
                          <label
                            htmlFor="quant-cost"
                            className="text-xs text-muted-foreground"
                          >
                            Fee + slippage (bps/side)
                          </label>
                          <Input
                            id="quant-cost"
                            type="number"
                            min={0}
                            max={500}
                            step={1}
                            value={costBps}
                            onChange={(e) => setCostBps(e.target.value)}
                            className="w-36"
                          />
                        </div>
                        <div className="space-y-1">
                          <label
                            htmlFor="quant-threshold"
                            className="text-xs text-muted-foreground"
                          >
                            Threshold P(UP) [0–1]
                          </label>
                          <Input
                            id="quant-threshold"
                            type="number"
                            min={0}
                            max={1}
                            step={0.05}
                            value={threshold}
                            onChange={(e) => setThreshold(e.target.value)}
                            className="w-36"
                          />
                        </div>
                        <div className="space-y-1">
                          <label
                            htmlFor="quant-capital"
                            className="text-xs text-muted-foreground"
                          >
                            Initial capital ({currencySymbol})
                          </label>
                          <Input
                            id="quant-capital"
                            type="number"
                            min={100}
                            step={1000}
                            value={initialCapital}
                            onChange={(e) => setInitialCapital(e.target.value)}
                            className="w-40"
                          />
                        </div>
                        <Button
                          type="button"
                          onClick={() => void handleRunBacktest()}
                          disabled={btLoading}
                        >
                          {btLoading ? "Running..." : "Run Backtest"}
                        </Button>
                      </div>

                      {btError && (
                        <Alert variant="destructive">
                          <AlertCircle className="size-4" />
                          <AlertTitle>Backtest Validation Error</AlertTitle>
                          <AlertDescription>{btError}</AlertDescription>
                        </Alert>
                      )}

                      {activeBacktest && (
                        <>
                          <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-6">
                            <Card size="sm">
                              <CardHeader>
                                <CardDescription>Strategy Return</CardDescription>
                                <CardTitle className="text-lg">
                                  {fmtSignedPct(activeBacktest.metrics.total_return)}
                                </CardTitle>
                              </CardHeader>
                              <CardContent className="text-xs text-muted-foreground">
                                B&amp;H: {fmtSignedPct(activeBacktest.metrics.bh_return)}
                              </CardContent>
                            </Card>
                            <Card size="sm">
                              <CardHeader>
                                <CardDescription>Sharpe</CardDescription>
                                <CardTitle className="text-lg">
                                  {fmtNum(activeBacktest.metrics.sharpe, 2)}
                                </CardTitle>
                              </CardHeader>
                              <CardContent className="text-xs text-muted-foreground">
                                Sortino: {fmtNum(activeBacktest.metrics.sortino, 2)}
                              </CardContent>
                            </Card>
                            <Card size="sm">
                              <CardHeader>
                                <CardDescription>Max Drawdown</CardDescription>
                                <CardTitle className="text-lg">
                                  {fmtPct(activeBacktest.metrics.max_drawdown)}
                                </CardTitle>
                              </CardHeader>
                              <CardContent className="text-xs text-muted-foreground">
                                B&amp;H: {fmtPct(activeBacktest.metrics.bh_max_drawdown)}
                              </CardContent>
                            </Card>
                            <Card size="sm">
                              <CardHeader>
                                <CardDescription>Trades</CardDescription>
                                <CardTitle className="text-lg">
                                  {activeBacktest.metrics.n_trades ?? 0}
                                </CardTitle>
                              </CardHeader>
                              <CardContent className="text-xs text-muted-foreground">
                                In market:{" "}
                                {fmtPct(activeBacktest.metrics.time_in_market, 0)}
                              </CardContent>
                            </Card>
                            <Card size="sm">
                              <CardHeader>
                                <CardDescription>Active Win Rate</CardDescription>
                                <CardTitle className="text-lg">
                                  {fmtPct(activeBacktest.metrics.active_win_rate)}
                                </CardTitle>
                              </CardHeader>
                              <CardContent className="text-xs text-muted-foreground">
                                Profit factor:{" "}
                                {fmtNum(activeBacktest.metrics.profit_factor, 2)}
                              </CardContent>
                            </Card>
                            <Card size="sm">
                              <CardHeader>
                                <CardDescription>Ending Equity</CardDescription>
                                <CardTitle className="text-lg">
                                  {fmtCurrency(
                                    activeBacktest.metrics.final_capital,
                                    currencySymbol,
                                    0
                                  )}
                                </CardTitle>
                              </CardHeader>
                              <CardContent className="text-xs text-muted-foreground">
                                B&amp;H:{" "}
                                {fmtCurrency(
                                  activeBacktest.metrics.bh_final_capital,
                                  currencySymbol,
                                  0
                                )}
                              </CardContent>
                            </Card>
                          </div>

                          <div className="grid gap-4 lg:grid-cols-2">
                            <Card>
                              <CardHeader>
                                <CardTitle>Equity Curve</CardTitle>
                              </CardHeader>
                              <CardContent>
                                <BacktestEquityChart
                                  data={activeBacktest.curve}
                                  currencySymbol={currencySymbol}
                                />
                              </CardContent>
                            </Card>

                            <Card>
                              <CardHeader>
                                <CardTitle>Underwater Drawdown (%)</CardTitle>
                              </CardHeader>
                              <CardContent>
                                <BacktestDrawdownChart data={activeBacktest.curve} />
                              </CardContent>
                            </Card>
                          </div>
                        </>
                      )}
                    </CardContent>
                  </Card>
                </TabsContent>

                <TabsContent value="compare" className="pt-3">
                  <ComparePanel defaultTicker={analysis.ticker} />
                </TabsContent>

                <TabsContent value="track-record" className="pt-3">
                  <TrackRecordPanel ticker={analysis.ticker} period={period} />
                </TabsContent>

                <TabsContent value="rag" className="pt-3">
                  <RagPanel ticker={analysis.ticker} apiKey={geminiKey} />
                </TabsContent>
              </Tabs>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
