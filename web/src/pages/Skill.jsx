import { useApi, fmt, pct } from '../api'
import { Card, Loading, Stat } from '../components/ui'
import { Reliability } from '../components/charts'
import Plot from '../components/Plot'

const ci = (c, d = 3) => (c ? `95% CI ${fmt(c[0], d)} – ${fmt(c[1], d)}` : '')

function GateChip({ label, status }) {
  const s = {
    better: ['bg-low/15 text-low border-low/40', '✓ significantly better'],
    tied: ['bg-moderate/15 text-moderate border-moderate/40', '≈ statistically tied'],
    worse: ['bg-severe/15 text-severe border-severe/40', '✗ worse'],
  }[status] || ['bg-line text-muted', status]
  return (
    <span className={`rounded-full border px-3 py-1 text-xs font-bold ${s[0]}`}>
      {label}: {s[1]}
    </span>
  )
}

export default function Skill() {
  const { data: m, error } = useApi('/api/skill')
  if (!m) return <Loading what="the skill scorecard" error={error} />
  const hs = m.models.HelioSentry
  const ps = m.models.Persistence
  const rows = Object.entries(m.models)
  const years = Object.entries(m.per_year)

  return (
    <div className="space-y-5">
      <div className="card flex flex-wrap items-center justify-between gap-3 px-5 py-4">
        <div>
          <div className="label">Held-out test set · never seen in training, tuning or calibration</div>
          <div className="mt-1 text-lg font-bold">
            {m.test_period[0].slice(0, 10)} → {m.test_period[1].slice(0, 10)} · {m.n_test_hours.toLocaleString()} hourly forecasts
          </div>
        </div>
        <div className="flex flex-wrap gap-2">
          <GateChip label="Brier vs persistence" status={m.gate.brier_vs_persistence} />
          <GateChip label="TSS vs persistence" status={m.gate.tss_vs_persistence} />
        </div>
      </div>
      <p className="-mt-2 px-1 text-xs leading-relaxed text-muted">
        Significance from 1,000 bootstrap resamples of 27-day blocks. <b className="text-ink">Better</b> means the whole 95% interval favours HelioSentry;
        <b className="text-ink"> tied</b> means the interval includes zero. The model, ensemble weights and alert rule were chosen on 1996–2022 only.
        The test years were scored twice: once for the first LightGBM model, and once after an out-of-fold selection on 2009–2022 replaced it.
        Both results are kept in <span className="font-mono">artifacts/history/</span>.
      </p>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Brier score (lower is better)" value={fmt(hs.Brier)} sub={`Persistence ${fmt(ps.Brier)} · ${ci(m.ci95.Brier)}`} color="#ff8a3d" />
        <Stat label="Brier skill vs persistence" value={`${(hs.BSS_persistence * 100).toFixed(0)}%`} sub={ci(m.ci95.BSS_persistence, 2)} color="#3ddc97" />
        <Stat label="TSS (true skill statistic)" value={fmt(hs.TSS, 2)} sub={`Persistence ${fmt(ps.TSS, 2)} · ${ci(m.ci95.TSS, 2)}`} color="#f5c451" />
        <Stat label="ROC AUC" value={fmt(hs.ROC_AUC)} sub={`POD ${pct(hs.POD)} · FAR ${pct(hs.FAR)}`} color="#5aa9ff" />
      </div>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
        <Card title="Every model on the same test hours">
          <div className="overflow-x-auto">
            <table className="w-full text-sm tabular">
              <thead>
                <tr className="text-left text-[11px] uppercase tracking-wider text-muted">
                  <th className="py-2 pr-3">Model</th><th className="pr-3 text-right">Brier ↓</th><th className="pr-3 text-right">BSS vs clim ↑</th>
                  <th className="pr-3 text-right">AUC ↑</th><th className="pr-3 text-right">TSS ↑</th><th className="pr-3 text-right">HSS ↑</th>
                  <th className="pr-3 text-right">POD</th><th className="text-right">FAR</th>
                </tr>
              </thead>
              <tbody>
                {rows.map(([name, r]) => (
                  <tr key={name} className={`border-t border-line/70 ${name === 'HelioSentry' ? 'bg-sun/10 font-bold' : ''}`}>
                    <td className="py-2 pr-3">{name}</td>
                    <td className="pr-3 text-right">{fmt(r.Brier)}</td>
                    <td className="pr-3 text-right">{fmt(r.BSS_clim, 2)}</td>
                    <td className="pr-3 text-right">{fmt(r.ROC_AUC)}</td>
                    <td className="pr-3 text-right">{fmt(r.TSS, 2)}</td>
                    <td className="pr-3 text-right">{fmt(r.HSS, 2)}</td>
                    <td className="pr-3 text-right">{pct(r.POD)}</td>
                    <td className="text-right">{pct(r.FAR)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-xs leading-relaxed text-muted">
            Brier = mean squared error of the probability. BSS = improvement over always forecasting the 1996–2021 average.
            TSS = hit rate minus false-alarm rate (insensitive to class imbalance). HelioSentry's yes/no alerts use an
            adaptive threshold: the M-flare rate of the previous 81 days, clipped to 5–60% (average {pct(m.threshold)} over the test period).
            This rule was chosen out-of-fold on 2009–2022.
            Confidence intervals: 1,000 bootstrap resamples of 27-day solar-rotation blocks.
          </p>
        </Card>
        <Card title="Reliability: when we say 30%, does it happen 30% of the time?">
          <Reliability curves={m.reliability} />
        </Card>
      </div>

      <Card title="Year by year (test period)">
        <Plot
          height={280}
          data={[
            { type: 'bar', name: 'HelioSentry Brier', x: years.map(([y]) => y), y: years.map(([, v]) => v.Brier), marker: { color: '#ff8a3d' } },
            { type: 'bar', name: 'Persistence Brier', x: years.map(([y]) => y), y: years.map(([, v]) => v.Brier_persistence), marker: { color: '#4b5b88' } },
            { type: 'scatter', mode: 'lines+markers', name: 'M-flare base rate', yaxis: 'y2', x: years.map(([y]) => y), y: years.map(([, v]) => v.base_rate), line: { color: '#f5c451' } },
          ]}
          layout={{
            barmode: 'group', xaxis: { type: 'category' },
            yaxis: { title: { text: 'Brier (lower = better)', font: { size: 11 } },
              range: [0, 1.15 * Math.max(...years.map(([, v]) => Math.max(v.Brier, v.Brier_persistence)))] },
            yaxis2: { overlaying: 'y', side: 'right', tickformat: '.0%', range: [0, 1], showgrid: false },
            margin: { l: 56, r: 48, t: 30, b: 36 },
          }}
        />
      </Card>
    </div>
  )
}
