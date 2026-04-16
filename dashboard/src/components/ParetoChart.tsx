"use client";

import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import type { BenchmarkResult } from "../lib/types";
import { BACKEND_COLORS } from "../lib/types";

interface Props {
  results: BenchmarkResult[];
  promptKey: string;
}

interface ParetoPoint {
  x: number;
  y: number;
  label: string;
  backend: string;
  bits: number;
  isPareto: boolean;
}

function computeParetoFrontier(points: ParetoPoint[]): Set<string> {
  // Pareto optimal: no other point has BOTH higher TPS and lower PPL
  const pareto = new Set<string>();
  for (const p of points) {
    const dominated = points.some(
      (q) => q.label !== p.label && q.x >= p.x && q.y <= p.y && (q.x > p.x || q.y < p.y)
    );
    if (!dominated) pareto.add(p.label);
  }
  return pareto;
}

export default function ParetoChart({ results, promptKey }: Props) {
  const filtered = results.filter(
    (r) => r.prompt_key === promptKey && r.perplexity != null && !isNaN(r.perplexity!)
  );

  if (!filtered.length) {
    return (
      <div
        style={{
          height: 300,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          color: "#71717a",
          fontSize: 13,
        }}
      >
        Run with --compute-perplexity to see Pareto chart
      </div>
    );
  }

  const points: ParetoPoint[] = filtered.map((r) => ({
    x: Math.round(r.tokens_per_sec * 10) / 10,
    y: Math.round(r.perplexity! * 100) / 100,
    label: `${r.backend}/${r.quant_label}`,
    backend: r.backend,
    bits: r.quant_bits,
    isPareto: false,
  }));

  const paretoSet = computeParetoFrontier(points);
  points.forEach((p) => {
    p.isPareto = paretoSet.has(p.label);
  });

  const llamaPoints = points.filter((p) => p.backend === "llama_cpp");
  const mlxPoints = points.filter((p) => p.backend === "mlx");

  const CustomTooltip = ({ active, payload }: any) => {
    if (!active || !payload?.length) return null;
    const d = payload[0].payload as ParetoPoint;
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
        <p style={{ color: "#f4f4f5", fontWeight: 600, marginBottom: 6 }}>{d.label}</p>
        <p style={{ color: "#a1a1aa" }}>
          Throughput: <strong style={{ color: "#4ade80" }}>{d.x} tok/s</strong>
        </p>
        <p style={{ color: "#a1a1aa" }}>
          Perplexity: <strong style={{ color: "#60a5fa" }}>{d.y}</strong>
        </p>
        <p style={{ color: "#a1a1aa" }}>Bits: {d.bits}</p>
        {d.isPareto && (
          <p style={{ color: "#e8ff47", marginTop: 4, fontSize: 11 }}>⭐ Pareto optimal</p>
        )}
      </div>
    );
  };

  const CustomDot = (props: any) => {
    const { cx, cy, payload } = props;
    const color = BACKEND_COLORS[payload.backend] ?? "#888";
    const isPareto = payload.isPareto;
    return (
      <g>
        {isPareto && (
          <circle cx={cx} cy={cy} r={12} fill={color} fillOpacity={0.15} stroke={color} strokeWidth={1} />
        )}
        <circle cx={cx} cy={cy} r={isPareto ? 6 : 4} fill={color} stroke="#0a0a0b" strokeWidth={2} />
        <text x={cx + 10} y={cy + 4} fontSize={10} fill="#71717a">
          {payload.bits}b
        </text>
      </g>
    );
  };

  return (
    <div>
      <p style={{ fontSize: 11, color: "#71717a", marginBottom: 8 }}>
        Top-right = faster + better quality. ⭐ = Pareto optimal (not dominated by any other config).
      </p>
      <ResponsiveContainer width="100%" height={300}>
        <ScatterChart margin={{ top: 10, right: 24, left: 0, bottom: 10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
          <XAxis
            dataKey="x"
            name="Throughput"
            unit=" tok/s"
            tick={{ fill: "#71717a", fontSize: 11 }}
            axisLine={{ stroke: "rgba(255,255,255,0.07)" }}
            tickLine={false}
            label={{ value: "Tokens/sec →", position: "insideBottomRight", offset: -8, fill: "#71717a", fontSize: 11 }}
          />
          <YAxis
            dataKey="y"
            name="Perplexity"
            tick={{ fill: "#71717a", fontSize: 11 }}
            axisLine={false}
            tickLine={false}
            width={52}
            label={{ value: "PPL ↓", angle: -90, position: "insideLeft", fill: "#71717a", fontSize: 11 }}
          />
          <ZAxis range={[60, 60]} />
          <Tooltip content={<CustomTooltip />} />
          <Scatter
            name="llama.cpp"
            data={llamaPoints}
            fill={BACKEND_COLORS.llama_cpp}
            shape={<CustomDot />}
          />
          <Scatter
            name="MLX"
            data={mlxPoints}
            fill={BACKEND_COLORS.mlx}
            shape={<CustomDot />}
          />
        </ScatterChart>
      </ResponsiveContainer>
      <div style={{ display: "flex", gap: 16, marginTop: 8, justifyContent: "center" }}>
        {[
          { label: "llama.cpp", color: BACKEND_COLORS.llama_cpp },
          { label: "MLX", color: BACKEND_COLORS.mlx },
        ].map(({ label, color }) => (
          <div key={label} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "#a1a1aa" }}>
            <div style={{ width: 10, height: 10, borderRadius: "50%", background: color }} />
            {label}
          </div>
        ))}
      </div>
    </div>
  );
}
