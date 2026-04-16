"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { BenchmarkResult, MetricKey } from "../lib/types";
import { BACKEND_COLORS, METRIC_LABELS, METRIC_LOWER_IS_BETTER } from "../lib/types";

interface Props {
  results: BenchmarkResult[];
  metric: MetricKey;
  promptKey: string;
}

const STD_MAP: Partial<Record<MetricKey, keyof BenchmarkResult>> = {
  ttft_ms: "ttft_std_ms",
  tokens_per_sec: "tps_std",
};

export default function MetricChart({ results, metric, promptKey }: Props) {
  const filtered = results.filter((r) => r.prompt_key === promptKey);

  // Build chart rows: one per (backend, quantization), sorted by bits
  const rows = filtered
    .filter((r) => {
      const val = r[metric];
      return typeof val === "number" && !isNaN(val as number) && (val as number) > 0;
    })
    .sort((a, b) => a.quant_bits - b.quant_bits || a.backend.localeCompare(b.backend))
    .map((r) => {
      const val = r[metric] as number;
      const stdKey = STD_MAP[metric];
      const std = stdKey ? (r[stdKey] as number) : 0;
      return {
        name: r.quant_label,
        backend: r.backend,
        value: Math.round(val * 10) / 10,
        errorBar: std > 0 ? [std, std] : undefined,
        fill: BACKEND_COLORS[r.backend] ?? "#888",
      };
    });

  const lowerBetter = METRIC_LOWER_IS_BETTER[metric];

  const CustomTooltip = ({ active, payload, label }: any) => {
    if (!active || !payload?.length) return null;
    const d = payload[0];
    return (
      <div
        style={{
          background: "#18181b",
          border: "1px solid rgba(255,255,255,0.12)",
          borderRadius: 8,
          padding: "10px 14px",
          fontSize: 12,
        }}
      >
        <p style={{ color: "#f4f4f5", fontWeight: 600, marginBottom: 4 }}>{label}</p>
        <p style={{ color: d.fill }}>
          {METRIC_LABELS[metric]}: <strong>{d.value}</strong>
        </p>
        <p style={{ color: "#71717a", fontSize: 11, marginTop: 4 }}>
          {lowerBetter ? "↓ lower is better" : "↑ higher is better"}
        </p>
      </div>
    );
  };

  if (!rows.length) {
    return (
      <div
        style={{
          height: 240,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          color: "#71717a",
          fontSize: 13,
        }}
      >
        No data for this metric
      </div>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={rows} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
        <XAxis
          dataKey="name"
          tick={{ fill: "#71717a", fontSize: 11 }}
          axisLine={{ stroke: "rgba(255,255,255,0.07)" }}
          tickLine={false}
        />
        <YAxis
          tick={{ fill: "#71717a", fontSize: 11 }}
          axisLine={false}
          tickLine={false}
          width={56}
        />
        <Tooltip content={<CustomTooltip />} />
        <Bar dataKey="value" radius={[4, 4, 0, 0]}>
          {rows.map((row, i) => (
            <rect key={i} fill={row.fill} />
          ))}
          {rows.some((r) => r.errorBar) && (
            <ErrorBar dataKey="errorBar" width={4} strokeWidth={2} stroke="rgba(255,255,255,0.3)" />
          )}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
