"use client";

import { useCallback, useEffect, useState } from "react";
import { BookmarkPlus, CheckCircle2, Database, RefreshCw } from "lucide-react";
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
  ApiError,
  getTrackRecord,
  logForecast,
  resolveForecasts,
  type TrackRecordResponse,
} from "@/lib/api";

function fmtPct(value: number | null | undefined, digits = 1): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

function fmtNum(value: number | null | undefined, digits = 2): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

export function TrackRecordPanel({
  ticker,
  period,
}: {
  ticker: string;
  period: string;
}) {
  const [filterByTicker, setFilterByTicker] = useState(true);
  const [loading, setLoading] = useState(false);
  const [actionBusy, setActionBusy] = useState<"log" | "resolve" | null>(null);
  const [dbOfflineMsg, setDbOfflineMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [data, setData] = useState<TrackRecordResponse | null>(null);

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setError(null);
    setDbOfflineMsg(null);
    try {
      const res = await getTrackRecord(filterByTicker ? ticker : undefined, 100);
      setData(res);
    } catch (err) {
      if (err instanceof ApiError && err.status === 503) {
        setDbOfflineMsg(err.message);
        setData(null);
      } else {
        const msg =
          err instanceof Error ? err.message : "Failed to load track record.";
        setError(msg);
      }
    } finally {
      setLoading(false);
    }
  }, [filterByTicker, ticker]);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  async function handleLogForecast() {
    setActionBusy("log");
    setError(null);
    setNotice(null);
    try {
      const logged = await logForecast(ticker, period);
      if (logged.status === "inserted") {
        setNotice(
          `Logged ${logged.ticker} forecast for ${logged.as_of_date} (${logged.model_name}).`
        );
      } else {
        setNotice(
          `Forecast already logged for ${logged.ticker} on ${logged.as_of_date} (${logged.model_name}).`
        );
      }
      await loadHistory();
    } catch (err) {
      if (err instanceof ApiError && err.status === 503) {
        setDbOfflineMsg(err.message);
      } else {
        setError(
          err instanceof Error ? err.message : "Could not log forecast."
        );
      }
    } finally {
      setActionBusy(null);
    }
  }

  async function handleResolvePending() {
    setActionBusy("resolve");
    setError(null);
    setNotice(null);
    try {
      const res = await resolveForecasts(ticker, "6mo");
      setNotice(
        `Checked ${res.checked} pending rows: ${res.resolved} resolved, ${res.still_pending} still pending.`
      );
      await loadHistory();
    } catch (err) {
      if (err instanceof ApiError && err.status === 503) {
        setDbOfflineMsg(err.message);
      } else {
        setError(
          err instanceof Error ? err.message : "Could not score pending forecasts."
        );
      }
    } finally {
      setActionBusy(null);
    }
  }

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Database className="size-4 text-sky-500" />
              Live Forecast Track Record
            </CardTitle>
            <CardDescription>
              Persist daily forecasts to PostgreSQL and score them out-of-sample once the next close arrives.
            </CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => setFilterByTicker((prev) => !prev)}
            >
              {filterByTicker ? `Showing: ${ticker}` : "Showing: All Tickers"}
            </Button>
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => void loadHistory()}
              disabled={loading || actionBusy !== null}
            >
              <RefreshCw className="size-3.5" />
              Refresh
            </Button>
            <Button
              type="button"
              size="sm"
              onClick={() => void handleLogForecast()}
              disabled={actionBusy !== null}
            >
              <BookmarkPlus className="size-3.5" />
              {actionBusy === "log" ? "Logging..." : "Log Today's Forecast"}
            </Button>
            <Button
              type="button"
              size="sm"
              variant="secondary"
              onClick={() => void handleResolvePending()}
              disabled={actionBusy !== null}
            >
              <CheckCircle2 className="size-3.5" />
              {actionBusy === "resolve" ? "Scoring..." : "Score Pending"}
            </Button>
          </div>
        </CardHeader>
      </Card>

      {dbOfflineMsg && (
        <Alert>
          <Database className="size-4" />
          <AlertTitle>PostgreSQL forecast logging is offline (optional)</AlertTitle>
          <AlertDescription className="space-y-1.5">
            <p>
              Start Postgres locally and set{" "}
              <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs">
                DATABASE_URL
              </code>{" "}
              for the FastAPI process to enable persistent forecast logging:
            </p>
            <p className="font-mono text-xs text-muted-foreground">
              docker compose up -d db ·
              DATABASE_URL=postgresql://stockuser:stockpass@localhost:5433/stockdb
            </p>
            <p className="text-xs text-muted-foreground">Status: {dbOfflineMsg}</p>
          </AlertDescription>
        </Alert>
      )}

      {error && (
        <Alert variant="destructive">
          <AlertTitle>Track Record Error</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {notice && (
        <Alert>
          <CheckCircle2 className="size-4 text-emerald-500" />
          <AlertTitle>Update</AlertTitle>
          <AlertDescription>{notice}</AlertDescription>
        </Alert>
      )}

      {loading && (
        <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {Array.from({ length: 6 }).map((_, idx) => (
            <Skeleton key={idx} className="h-24 w-full rounded-xl" />
          ))}
        </div>
      )}

      {!loading && data && (
        <>
          <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-6">
            <Card size="sm">
              <CardHeader>
                <CardDescription>Total Logged</CardDescription>
                <CardTitle className="text-xl">{data.metrics.total_logged}</CardTitle>
              </CardHeader>
            </Card>
            <Card size="sm">
              <CardHeader>
                <CardDescription>Resolved</CardDescription>
                <CardTitle className="text-xl">{data.metrics.resolved_count}</CardTitle>
              </CardHeader>
            </Card>
            <Card size="sm">
              <CardHeader>
                <CardDescription>Pending</CardDescription>
                <CardTitle className="text-xl">{data.metrics.pending_count}</CardTitle>
              </CardHeader>
            </Card>
            <Card size="sm">
              <CardHeader>
                <CardDescription>Live Accuracy</CardDescription>
                <CardTitle className="text-xl">
                  {fmtPct(data.metrics.live_accuracy)}
                </CardTitle>
              </CardHeader>
            </Card>
            <Card size="sm">
              <CardHeader>
                <CardDescription>Mean Brier</CardDescription>
                <CardTitle className="text-xl">
                  {fmtNum(data.metrics.mean_brier, 4)}
                </CardTitle>
              </CardHeader>
            </Card>
            <Card size="sm">
              <CardHeader>
                <CardDescription>UP / DOWN Calls</CardDescription>
                <CardTitle className="text-xl">
                  {data.metrics.up_calls} / {data.metrics.down_calls}
                </CardTitle>
              </CardHeader>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Logged Forecasts</CardTitle>
            </CardHeader>
            <CardContent>
              {data.rows.length === 0 ? (
                <p className="py-6 text-center text-sm text-muted-foreground">
                  No forecasts logged yet. Click <strong>Log Today&apos;s Forecast</strong> to record
                  the current prediction.
                </p>
              ) : (
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>As-Of Date</TableHead>
                      <TableHead>Ticker</TableHead>
                      <TableHead>Model</TableHead>
                      <TableHead className="text-right">P(UP)</TableHead>
                      <TableHead>Call</TableHead>
                      <TableHead className="text-right">Last Close</TableHead>
                      <TableHead className="text-right">Forecast</TableHead>
                      <TableHead>Actual Date</TableHead>
                      <TableHead className="text-right">Actual Close</TableHead>
                      <TableHead>Outcome</TableHead>
                      <TableHead className="text-right">Brier</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {data.rows.map((row) => (
                      <TableRow key={row.id}>
                        <TableCell className="font-mono text-xs">{row.as_of_date}</TableCell>
                        <TableCell className="font-semibold">{row.ticker}</TableCell>
                        <TableCell>{row.model_name}</TableCell>
                        <TableCell className="text-right">{fmtPct(row.prob_up)}</TableCell>
                        <TableCell>
                          <Badge variant={row.predicted_up === 1 ? "secondary" : "outline"}>
                            {row.predicted_up === 1 ? "UP" : "DOWN"}
                          </Badge>
                        </TableCell>
                        <TableCell className="text-right">{fmtNum(row.last_close)}</TableCell>
                        <TableCell className="text-right">
                          {fmtNum(row.forecast_close)}
                        </TableCell>
                        <TableCell className="font-mono text-xs">
                          {row.actual_date ?? "Pending"}
                        </TableCell>
                        <TableCell className="text-right">
                          {fmtNum(row.actual_close)}
                        </TableCell>
                        <TableCell>
                          {row.is_correct === null ? (
                            <Badge variant="outline">Pending</Badge>
                          ) : row.is_correct ? (
                            <Badge className="bg-emerald-500/15 text-emerald-600 dark:text-emerald-400">
                              Correct
                            </Badge>
                          ) : (
                            <Badge variant="destructive">Missed</Badge>
                          )}
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {fmtNum(row.brier_error, 4)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              )}
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
