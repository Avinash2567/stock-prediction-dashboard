"use client";

import { useState } from "react";
import { AlertCircle, GitCompareArrows, Plus, X } from "lucide-react";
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
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import {
  CompareDrawdownChart,
  CompareGrowthChart,
} from "@/components/dashboard-charts";
import { ApiError, compareStocks, type CompareResponse } from "@/lib/api";

const PRESET_TICKERS = [
  "AAPL",
  "MSFT",
  "GOOGL",
  "NVDA",
  "RELIANCE.NS",
  "TCS.NS",
  "INFY.NS",
];

function initialTickersFor(defaultTicker?: string): string[] {
  const cur = (defaultTicker ?? "").trim().toUpperCase();
  if (!cur) {
    return ["AAPL", "MSFT"];
  }
  const peer = cur.endsWith(".NS")
    ? cur === "TCS.NS"
      ? "RELIANCE.NS"
      : "TCS.NS"
    : cur === "MSFT"
      ? "AAPL"
      : "MSFT";
  return [cur, peer];
}

function correlationCellStyle(value: number | null | undefined): React.CSSProperties {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return {};
  }
  const alpha = 0.08 + 0.42 * Math.min(1, Math.abs(value));
  if (value >= 0) {
    return { backgroundColor: `rgba(16, 185, 129, ${alpha.toFixed(3)})` };
  }
  return { backgroundColor: `rgba(239, 68, 68, ${alpha.toFixed(3)})` };
}

function formatMetric(value: number | null | undefined, suffix = ""): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "—";
  }
  return `${value.toFixed(2)}${suffix}`;
}

export function ComparePanel({ defaultTicker }: { defaultTicker?: string }) {
  const [tickers, setTickers] = useState<string[]>(() =>
    initialTickersFor(defaultTicker)
  );
  const [tickerDraft, setTickerDraft] = useState("");
  const [startDate, setStartDate] = useState("2022-01-01");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CompareResponse | null>(null);

  function addTicker(raw: string) {
    const clean = raw.trim().toUpperCase();
    if (!clean) return;
    setError(null);
    setTickers((prev) => {
      if (prev.includes(clean)) return prev;
      if (prev.length >= 3) return prev;
      return [...prev, clean];
    });
    setTickerDraft("");
  }

  function removeTicker(sym: string) {
    setTickers((prev) => prev.filter((t) => t !== sym));
  }

  function togglePreset(sym: string) {
    setError(null);
    setTickers((prev) => {
      if (prev.includes(sym)) {
        return prev.filter((t) => t !== sym);
      }
      if (prev.length >= 3) {
        return prev;
      }
      return [...prev, sym];
    });
  }

  async function handleCompare() {
    if (tickers.length < 2 || tickers.length > 3) {
      setError("Select 2 to 3 distinct tickers before comparing.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const data = await compareStocks(tickers, startDate);
      setResult(data);
    } catch (err) {
      const msg =
        err instanceof ApiError || err instanceof Error
          ? err.message
          : "Failed to compare selected stocks.";
      setError(msg);
    } finally {
      setLoading(false);
    }
  }

  const errorEntries = result ? Object.entries(result.errors ?? {}) : [];

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <GitCompareArrows className="size-4 text-sky-500" />
            Multi-Stock Comparison
          </CardTitle>
          <CardDescription>
            Compare 2 to 3 tickers on Growth-of-100, drawdowns, and daily return correlation.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            {tickers.map((sym) => (
              <Badge key={sym} variant="secondary" className="gap-1.5 px-2.5 py-1 text-xs">
                {sym}
                <button
                  type="button"
                  aria-label={`Remove ${sym}`}
                  onClick={() => removeTicker(sym)}
                  className="rounded-full hover:text-destructive"
                >
                  <X className="size-3" />
                </button>
              </Badge>
            ))}
            {tickers.length < 3 && (
              <div className="flex items-center gap-1.5">
                <Input
                  value={tickerDraft}
                  onChange={(e) => setTickerDraft(e.target.value.toUpperCase())}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      addTicker(tickerDraft);
                    }
                  }}
                  placeholder="Add ticker (e.g. NVDA)"
                  className="h-8 w-40"
                />
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() => addTicker(tickerDraft)}
                  disabled={!tickerDraft.trim()}
                >
                  <Plus className="size-3.5" />
                  Add
                </Button>
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-xs text-muted-foreground mr-1">Presets:</span>
            {PRESET_TICKERS.map((sym) => {
              const selected = tickers.includes(sym);
              return (
                <Button
                  key={sym}
                  type="button"
                  size="xs"
                  variant={selected ? "default" : "outline"}
                  onClick={() => togglePreset(sym)}
                  disabled={!selected && tickers.length >= 3}
                >
                  {sym}
                </Button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-end gap-3">
            <div className="space-y-1">
              <label htmlFor="compare-start-date" className="text-xs text-muted-foreground">
                Start date
              </label>
              <Input
                id="compare-start-date"
                type="date"
                value={startDate}
                onChange={(e) => setStartDate(e.target.value)}
                className="w-40"
              />
            </div>
            <Button
              type="button"
              onClick={handleCompare}
              disabled={loading || tickers.length < 2 || tickers.length > 3}
            >
              {loading ? "Comparing..." : "Compare Stocks"}
            </Button>
          </div>
        </CardContent>
      </Card>

      {error && (
        <Alert variant="destructive">
          <AlertCircle className="size-4" />
          <AlertTitle>Comparison Error</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {loading && (
        <Card>
          <CardContent className="space-y-3 pt-4">
            <Skeleton className="h-6 w-56" />
            <Skeleton className="h-[300px] w-full" />
          </CardContent>
        </Card>
      )}

      {!loading && !result && !error && (
        <Card className="border-dashed">
          <CardContent className="py-8 text-center text-sm text-muted-foreground">
            Pick 2 to 3 tickers and click <strong>Compare Stocks</strong> to load normalized growth,
            drawdowns, and correlation.
          </CardContent>
        </Card>
      )}

      {!loading && result && (
        <div className="space-y-4">
          {errorEntries.length > 0 && (
            <Alert>
              <AlertCircle className="size-4" />
              <AlertTitle>Partial ticker warnings</AlertTitle>
              <AlertDescription>
                {errorEntries.map(([sym, msg]) => `${sym}: ${msg}`).join(" · ")}
              </AlertDescription>
            </Alert>
          )}

          <Alert>
            <AlertTitle className="flex flex-wrap items-center gap-2">
              <span>Diversification Check:</span>
              <Badge
                variant={
                  result.diversification.label === "High Overlap"
                    ? "destructive"
                    : "secondary"
                }
              >
                {result.diversification.label}
              </Badge>
              <span className="text-xs font-normal text-muted-foreground">
                Avg pairwise correlation: {result.diversification.avg_corr.toFixed(2)} (
                {result.overlap_days} overlapping sessions, {result.start_date} to {result.end_date})
              </span>
            </AlertTitle>
            <AlertDescription>{result.diversification.note}</AlertDescription>
          </Alert>

          <Card>
            <CardHeader>
              <CardTitle>Summary Metrics</CardTitle>
            </CardHeader>
            <CardContent>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Ticker</TableHead>
                    <TableHead className="text-right">Total Return</TableHead>
                    <TableHead className="text-right">CAGR</TableHead>
                    <TableHead className="text-right">Ann. Volatility</TableHead>
                    <TableHead className="text-right">Sharpe</TableHead>
                    <TableHead className="text-right">Max Drawdown</TableHead>
                    <TableHead className="text-right">Worst Day</TableHead>
                    <TableHead className="text-right">Best Day</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {result.metrics.map((row) => (
                    <TableRow key={row.Ticker}>
                      <TableCell className="font-semibold">{row.Ticker}</TableCell>
                      <TableCell className="text-right">
                        {formatMetric(row["Total Return (%)"], "%")}
                      </TableCell>
                      <TableCell className="text-right">
                        {formatMetric(row["CAGR (%)"], "%")}
                      </TableCell>
                      <TableCell className="text-right">
                        {formatMetric(row["Ann. Volatility (%)"], "%")}
                      </TableCell>
                      <TableCell className="text-right">{formatMetric(row.Sharpe)}</TableCell>
                      <TableCell className="text-right">
                        {formatMetric(row["Max Drawdown (%)"], "%")}
                      </TableCell>
                      <TableCell className="text-right">
                        {formatMetric(row["Worst Day (%)"], "%")}
                      </TableCell>
                      <TableCell className="text-right">
                        {formatMetric(row["Best Day (%)"], "%")}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </CardContent>
          </Card>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Growth of 100 (Rebased)</CardTitle>
                <CardDescription>
                  Normalizing each stock to 100 removes share-price and currency differences.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <CompareGrowthChart data={result.normalized} tickers={result.tickers} />
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Underwater Drawdowns (%)</CardTitle>
                <CardDescription>
                  Peak-to-trough percentage declines over overlapping trading sessions.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <CompareDrawdownChart data={result.drawdowns} tickers={result.tickers} />
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Daily Return Correlation Matrix</CardTitle>
              <CardDescription>
                Green indicates positive co-movement; red indicates inverse movement.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Ticker</TableHead>
                    {result.tickers.map((col) => (
                      <TableHead key={col} className="text-center">
                        {col}
                      </TableHead>
                    ))}
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {result.correlation.map((row) => (
                    <TableRow key={row.ticker}>
                      <TableCell className="font-semibold">{row.ticker}</TableCell>
                      {result.tickers.map((col) => {
                        const rawVal = row[col];
                        const numVal = typeof rawVal === "number" ? rawVal : null;
                        return (
                          <TableCell
                            key={col}
                            style={correlationCellStyle(numVal)}
                            className="text-center font-mono text-xs"
                          >
                            {numVal !== null && Number.isFinite(numVal)
                              ? numVal.toFixed(2)
                              : "—"}
                          </TableCell>
                        );
                      })}
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
