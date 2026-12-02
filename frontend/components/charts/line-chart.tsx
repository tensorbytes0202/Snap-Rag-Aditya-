type Series = { label: string; values: Array<number | null>; className: string };

/**
 * Small dependency-free line chart for values in [0, 1]. Drawn with SVG so it
 * follows the theme through `currentColor`-based classes and stays crisp.
 */
export function LineChart({ series, xLabel = "Turn", height = 160 }: { series: Series[]; xLabel?: string; height?: number }) {
  const length = Math.max(0, ...series.map((s) => s.values.length));
  if (length === 0) return null;

  const width = 600;
  const pad = { l: 32, r: 8, t: 8, b: 22 };
  const x = (i: number) => pad.l + (length === 1 ? (width - pad.l - pad.r) / 2 : (i / (length - 1)) * (width - pad.l - pad.r));
  const y = (v: number) => pad.t + (1 - Math.min(1, Math.max(0, v))) * (height - pad.t - pad.b);

  return (
    <figure>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full" role="img" aria-label={series.map((s) => s.label).join(" and ") + " per turn"}>
        {[0, 0.5, 1].map((tick) => (
          <g key={tick}>
            <line x1={pad.l} x2={width - pad.r} y1={y(tick)} y2={y(tick)} className="stroke-border" strokeDasharray={tick === 0 ? undefined : "3 4"} />
            <text x={pad.l - 6} y={y(tick) + 4} textAnchor="end" className="fill-muted-foreground text-[10px]">
              {tick}
            </text>
          </g>
        ))}
        {series.map((s) => {
          const points = s.values.map((v, i) => (v == null ? null : [x(i), y(v)] as const));
          const path = points.filter(Boolean).map((p, i) => `${i ? "L" : "M"}${p![0].toFixed(1)},${p![1].toFixed(1)}`).join(" ");
          return (
            <g key={s.label} className={s.className}>
              <path d={path} fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
              {points.map((p, i) => (p ? <circle key={i} cx={p[0]} cy={p[1]} r="3" fill="currentColor" /> : null))}
            </g>
          );
        })}
        <text x={(width + pad.l) / 2} y={height - 4} textAnchor="middle" className="fill-muted-foreground text-[10px]">
          {xLabel} →
        </text>
      </svg>
      <figcaption className="mt-2 flex flex-wrap gap-4 text-xs text-muted-foreground">
        {series.map((s) => (
          <span key={s.label} className={`inline-flex items-center gap-1.5 ${s.className}`}>
            <span className="h-0.5 w-4 rounded bg-current" /> <span className="text-muted-foreground">{s.label}</span>
          </span>
        ))}
      </figcaption>
    </figure>
  );
}
