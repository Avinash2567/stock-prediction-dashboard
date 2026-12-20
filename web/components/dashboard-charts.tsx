"use client";

import { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  BacktestCurveRow,
  CalibrationInfo,
  CompareSeriesRow,
  PriceHistoryRow,
  ShapGlobalRow,
  ShapLocalRow,
} from "@/lib/api";

const SERIES_COLORS = ["#38bdf8", "#10b981", "#f59e0b"];

const TOOLTIP_STYLE = {
  backgroundColor: "var(--popover)",
  borderColor: "var(--border)",
  borderRadius: "0.5rem",
  color: "var(--popover-foreground)",
  fontSize: "12px",
};

const AXIS_TICK = {
  fill: "var(--muted-foreground)",
  fontSize: 11,
};

function formatNum(value: unknown, digits = 2): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "—";
  }
  return value.toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function computeSma(values: Array<number | null>, window: number, index: number): number | null {
  if (index + 1 < window) {
    return null;
  }
  let sum = 0;
  for (let i = index - window + 1; i <= index; i++) {
    const v = values[i];
    if (typeof v !== "number" || !Number.isFinite(v)) {
      return null;
    }
    sum += v;
  }
  return sum / window;
}

export function PriceSmaChart({
  data,
  currencySymbol = "$",
}: {
  data: PriceHistoryRow[];
  currencySymbol?: string;
}) {
  const chartData = useMemo(() => {
    const closes = data.map((row) => row.Close);
    return data.map((row, idx) => ({
      date: row.date,
      close: row.Close,
      sma20: computeSma(closes, 20, idx),
      sma50: computeSma(closes, 50, idx),
    }));
  }, [data]);

  if (!chartData.length) {
    return (
      <div className="flex h-[300px] w-full min-w-0 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
        No price history available.
      </div>
    );
  }

  return (
    <div className="h-[300px] w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={chartData} margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" opacity={0.5} />
          <XAxis dataKey="date" tick={AXIS_TICK} minTickGap={32} />
          <YAxis
            tick={AXIS_TICK}
            domain={["auto", "auto"]}
            width={64}
            tickFormatter={(v) => `${currencySymbol}${formatNum(v, 0)}`}
          />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(value, name) => [`${currencySymbol}${formatNum(value, 2)}`, String(name)]}
          />
          <Legend wrapperStyle={{ fontSize: "12px" }} />
          <Line
            type="monotone"
            dataKey="close"
            name="Close"
            stroke="#38bdf8"
            strokeWidth={2}
            dot={false}
          />
          <Line
            type="monotone"
            dataKey="sma20"
            name="20D SMA"
            stroke="#f59e0b"
            strokeWidth={1.75}
            dot={false}
            connectNulls={false}
          />
          <Line
            type="monotone"
            dataKey="sma50"
            name="50D SMA"
            stroke="#a855f7"
            strokeWidth={1.75}
            dot={false}
            connectNulls={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function BacktestEquityChart({
  data,
  currencySymbol = "$",
}: {
  data: BacktestCurveRow[];
  currencySymbol?: string;
}) {
  if (!data.length) {
    return (
      <div className="flex h-[300px] w-full min-w-0 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
        No backtest curve available.
      </div>
    );
  }

  return (
    <div className="h-[300px] w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" opacity={0.5} />
          <XAxis dataKey="date" tick={AXIS_TICK} minTickGap={32} />
          <YAxis
            tick={AXIS_TICK}
            domain={["auto", "auto"]}
            width={72}
            tickFormatter={(v) => `${currencySymbol}${formatNum(v, 0)}`}
          />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(value, name) => [`${currencySymbol}${formatNum(value, 2)}`, String(name)]}
          />
          <Legend wrapperStyle={{ fontSize: "12px" }} />
          <Line
            type="monotone"
            dataKey="strategy_equity"
            name="Model Strategy"
            stroke="#10b981"
            strokeWidth={2}
            dot={false}
          />
          <Line
            type="monotone"
            dataKey="buy_hold_equity"
            name="Buy & Hold"
            stroke="#94a3b8"
            strokeWidth={1.75}
            strokeDasharray="5 5"
            dot={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function BacktestDrawdownChart({ data }: { data: BacktestCurveRow[] }) {
  const chartData = useMemo(
    () =>
      data.map((row) => ({
        date: row.date,
        strategy_dd_pct:
          typeof row.strategy_dd === "number" && Number.isFinite(row.strategy_dd)
            ? row.strategy_dd * 100
            : null,
        bh_dd_pct:
          typeof row.bh_dd === "number" && Number.isFinite(row.bh_dd)
            ? row.bh_dd * 100
            : null,
      })),
    [data]
  );

  if (!chartData.length) {
    return (
      <div className="flex h-[300px] w-full min-w-0 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
        No drawdown data available.
      </div>
    );
  }

  return (
    <div className="h-[300px] w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={chartData} margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" opacity={0.5} />
          <XAxis dataKey="date" tick={AXIS_TICK} minTickGap={32} />
          <YAxis
            tick={AXIS_TICK}
            domain={["auto", 0]}
            width={56}
            tickFormatter={(v) => `${formatNum(v, 1)}%`}
          />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(value, name) => [`${formatNum(value, 2)}%`, String(name)]}
          />
          <Legend wrapperStyle={{ fontSize: "12px" }} />
          <ReferenceLine y={0} stroke="var(--border)" />
          <Line
            type="monotone"
            dataKey="strategy_dd_pct"
            name="Strategy DD (%)"
            stroke="#ef4444"
            strokeWidth={2}
            dot={false}
          />
          <Line
            type="monotone"
            dataKey="bh_dd_pct"
            name="Buy & Hold DD (%)"
            stroke="#94a3b8"
            strokeWidth={1.75}
            strokeDasharray="5 5"
            dot={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ShapLocalChart({
  data,
  outputSpace,
}: {
  data: ShapLocalRow[];
  outputSpace?: string;
}) {
  const chartData = useMemo(
    () =>
      data
        .filter(
          (row) => typeof row.shap_value === "number" && Number.isFinite(row.shap_value)
        )
        .slice(0, 10)
        .map((row) => ({
          label: `${row.feature} (${formatNum(row.value, 3)})`,
          shap_value: row.shap_value ?? 0,
        }))
        .reverse(),
    [data]
  );

  if (!chartData.length) {
    return (
      <div className="flex h-[300px] w-full min-w-0 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
        Local SHAP attributions unavailable.
      </div>
    );
  }

  return (
    <div className="h-[300px] w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={chartData}
          layout="vertical"
          margin={{ top: 8, right: 20, left: 16, bottom: 8 }}
        >
          <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" opacity={0.5} />
          <XAxis type="number" tick={AXIS_TICK} />
          <YAxis
            type="category"
            dataKey="label"
            width={150}
            tick={AXIS_TICK}
          />
          <ReferenceLine x={0} stroke="var(--muted-foreground)" strokeDasharray="3 3" />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(value) => [
              formatNum(value, 4),
              `SHAP (${outputSpace || "impact"})`,
            ]}
          />
          <Bar dataKey="shap_value" name="SHAP Impact" radius={[0, 4, 4, 0]}>
            {chartData.map((entry, idx) => (
              <Cell
                key={`${entry.label}-${idx}`}
                fill={entry.shap_value >= 0 ? "#10b981" : "#ef4444"}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ShapGlobalChart({ data }: { data: ShapGlobalRow[] }) {
  const chartData = useMemo(
    () =>
      data
        .filter(
          (row) =>
            typeof row.mean_abs_shap === "number" &&
            Number.isFinite(row.mean_abs_shap)
        )
        .slice(0, 10)
        .map((row) => ({
          feature: row.feature,
          mean_abs_shap: row.mean_abs_shap ?? 0,
        }))
        .reverse(),
    [data]
  );

  if (!chartData.length) {
    return (
      <div className="flex h-[300px] w-full min-w-0 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
        Global SHAP importances unavailable.
      </div>
    );
  }

  return (
    <div className="h-[300px] w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={chartData}
          layout="vertical"
          margin={{ top: 8, right: 20, left: 16, bottom: 8 }}
        >
          <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" opacity={0.5} />
          <XAxis type="number" tick={AXIS_TICK} />
          <YAxis type="category" dataKey="feature" width={120} tick={AXIS_TICK} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(value) => [formatNum(value, 4), "Mean |SHAP|"]}
          />
          <Bar
            dataKey="mean_abs_shap"
            name="Mean |SHAP|"
            fill="#38bdf8"
            radius={[0, 4, 4, 0]}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function CalibrationChart({ calibration }: { calibration: CalibrationInfo | null }) {
  const chartData = useMemo(() => {
    const rawPoints = (calibration?.reliability ?? [])
      .filter(
        (p) =>
          typeof p.mean_pred === "number" &&
          Number.isFinite(p.mean_pred) &&
          typeof p.actual_up_rate === "number" &&
          Number.isFinite(p.actual_up_rate)
      )
      .map((p) => ({
        x: p.mean_pred as number,
        ideal: p.mean_pred as number,
        actual: p.actual_up_rate as number,
        count: p.count ?? null,
      }));

    const hasZero = rawPoints.some((p) => Math.abs(p.x) < 1e-6);
    const hasOne = rawPoints.some((p) => Math.abs(p.x - 1) < 1e-6);
    if (!hasZero) {
      rawPoints.push({ x: 0, ideal: 0, actual: Number.NaN, count: null });
    }
    if (!hasOne) {
      rawPoints.push({ x: 1, ideal: 1, actual: Number.NaN, count: null });
    }

    return rawPoints
      .sort((a, b) => a.x - b.x)
      .map((p) => ({
        x: p.x,
        ideal: p.ideal,
        actual: Number.isFinite(p.actual) ? p.actual : null,
        count: p.count,
      }));
  }, [calibration]);

  if (!calibration || !calibration.reliability?.length) {
    return (
      <div className="flex h-[300px] w-full min-w-0 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
        Calibration reliability bins unavailable.
      </div>
    );
  }

  return (
    <div className="h-[300px] w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={chartData} margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" opacity={0.5} />
          <XAxis
            type="number"
            dataKey="x"
            domain={[0, 1]}
            tick={AXIS_TICK}
            tickFormatter={(v) => `${Math.round(Number(v) * 100)}%`}
          />
          <YAxis
            type="number"
            domain={[0, 1]}
            tick={AXIS_TICK}
            width={52}
            tickFormatter={(v) => `${Math.round(Number(v) * 100)}%`}
          />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            labelFormatter={(label) => `Predicted P(UP): ${formatNum(Number(label) * 100, 1)}%`}
            formatter={(value, name) => [`${formatNum(Number(value) * 100, 1)}%`, String(name)]}
          />
          <Legend wrapperStyle={{ fontSize: "12px" }} />
          <Line
            type="linear"
            dataKey="ideal"
            name="y = x (Perfect)"
            stroke="#94a3b8"
            strokeDasharray="5 5"
            dot={false}
            isAnimationActive={false}
          />
          <Line
            type="monotone"
            dataKey="actual"
            name={calibration.method}
            stroke="#38bdf8"
            strokeWidth={2}
            connectNulls
            dot={{ r: 4, fill: "#38bdf8" }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function CompareGrowthChart({
  data,
  tickers,
}: {
  data: CompareSeriesRow[];
  tickers: string[];
}) {
  if (!data.length || !tickers.length) {
    return (
      <div className="flex h-[300px] w-full min-w-0 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
        No Growth-of-100 data available.
      </div>
    );
  }

  return (
    <div className="h-[300px] w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" opacity={0.5} />
          <XAxis dataKey="date" tick={AXIS_TICK} minTickGap={32} />
          <YAxis
            tick={AXIS_TICK}
            domain={["auto", "auto"]}
            width={58}
            tickFormatter={(v) => formatNum(v, 0)}
          />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(value, name) => [formatNum(value, 2), String(name)]}
          />
          <Legend wrapperStyle={{ fontSize: "12px" }} />
          <ReferenceLine y={100} stroke="var(--border)" strokeDasharray="3 3" />
          {tickers.map((ticker, idx) => (
            <Line
              key={ticker}
              type="monotone"
              dataKey={ticker}
              name={ticker}
              stroke={SERIES_COLORS[idx % SERIES_COLORS.length]}
              strokeWidth={2}
              dot={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function CompareDrawdownChart({
  data,
  tickers,
}: {
  data: CompareSeriesRow[];
  tickers: string[];
}) {
  const chartData = useMemo(
    () =>
      data.map((row) => {
        const next: Record<string, string | number | null> = { date: row.date };
        for (const ticker of tickers) {
          const val = row[ticker];
          next[ticker] =
            typeof val === "number" && Number.isFinite(val) ? val * 100 : null;
        }
        return next;
      }),
    [data, tickers]
  );

  if (!chartData.length || !tickers.length) {
    return (
      <div className="flex h-[300px] w-full min-w-0 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
        No drawdown comparison data available.
      </div>
    );
  }

  return (
    <div className="h-[300px] w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={chartData} margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" opacity={0.5} />
          <XAxis dataKey="date" tick={AXIS_TICK} minTickGap={32} />
          <YAxis
            tick={AXIS_TICK}
            domain={["auto", 0]}
            width={56}
            tickFormatter={(v) => `${formatNum(v, 1)}%`}
          />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(value, name) => [`${formatNum(value, 2)}%`, String(name)]}
          />
          <Legend wrapperStyle={{ fontSize: "12px" }} />
          <ReferenceLine y={0} stroke="var(--border)" />
          {tickers.map((ticker, idx) => (
            <Line
              key={ticker}
              type="monotone"
              dataKey={ticker}
              name={`${ticker} DD (%)`}
              stroke={SERIES_COLORS[idx % SERIES_COLORS.length]}
              strokeWidth={2}
              dot={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
