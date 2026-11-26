import { useMemo } from 'react'
import { useApi, fmt, pct } from '../api'
import { Card, Loading, Stat } from '../components/ui'
import { Reliability } from '../components/charts'
import Plot from '../components/Plot'

export default function Compare() {
  const { data: c, error } = useApi('/api/compare')
  const timeline = useMemo(() => {
    if (!c) return null
    const d = c.daily
    const ev = d.t.filter((_, i) => d.y[i] === 1)
    return [
      { x: d.t, y: d.noaa, type: 'scatter', mode: 'lines', name: 'NOAA SWPC', line: { color: '#5aa9ff', width: 1.5, shape: 'hv' } },
      { x: d.t, y: d.ours, type: 'scatter', mode: 'lines', name: 'HelioSentry', line: { color: '#ff8a3d', width: 1.8 } },
      { x: ev, y: ev.map(() => 1.03), type: 'scatter', mode: 'markers', name: 'M-flare day', marker: { symbol: 'line-ns-open', size: 8, color: '#ff4d6d' }, hoverinfo: 'x' },
    ]
  }, [c])
  if (!c) return <Loading what="the NOAA comparison" error={error} />
  const s = c.summary
  const N = s['NOAA SWPC'], H = s.HelioSentry, Hs = s['HelioSentry (22:00 cut-off)']
  const better = H.Brier < N.Brier
  const rows = [['NOAA SWPC (human forecasters)', N], ['HelioSentry', H], ['HelioSentry, same 22:00 data cut-off as NOAA', Hs]]

  return (
    <div className="space-y-5">
      <div className="card px-5 py-4">
        <div className="label">Head-to-head on {s.n_days} days ({s.years.join('–')}), both scored against GOES flare records</div>
        <p className="mt-1 text-lg font-bold">
          {better
            ? <>HelioSentry's Brier score is <span className="text-low">{(((N.Brier - H.Brier) / N.Brier) * 100).toFixed(0)}% lower</span> than NOAA's official daily M-class forecast.</>
            : <>NOAA's official forecast still scores a lower Brier ({fmt(N.Brier)} vs {fmt(H.Brier)}). HelioSentry adds hourly updates and explanations.</>}
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Brier · HelioSentry" value={fmt(H.Brier)} color="#ff8a3d" sub="lower is better" />
        <Stat label="Brier · NOAA SWPC" value={fmt(N.Brier)} color="#5aa9ff" sub="same days, same labels" />
        <Stat label="TSS · HelioSentry / NOAA" value={`${fmt(H.TSS, 2)} / ${fmt(N.TSS, 2)}`} color="#f5c451" sub="same adaptive alert rule for both" />
        <Stat label="Today" value={c.today ? `${pct(c.today.ours)} / ${pct(c.today.noaa)}` : '–'} sub="HelioSentry / NOAA" />
      </div>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <Card title="Scores on identical days">
          <div className="overflow-x-auto">
            <table className="w-full text-sm tabular">
              <thead>
                <tr className="text-left text-[11px] uppercase tracking-wider text-muted">
                  <th className="py-2 pr-3">Forecast</th><th className="pr-3 text-right">Brier ↓</th><th className="pr-3 text-right">BSS vs clim ↑</th>
                  <th className="pr-3 text-right">AUC ↑</th><th className="pr-3 text-right">TSS ↑</th><th className="pr-3 text-right">POD</th><th className="text-right">FAR</th>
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
                    <td className="pr-3 text-right">{pct(r.POD)}</td>
                    <td className="text-right">{pct(r.FAR)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-xs leading-relaxed text-muted">
            NOAA issues at 22:00 UTC for the next UTC day. HelioSentry is scored at 00:00 UTC for the same day, and also with its
            inputs cut off at 22:00 UTC, the same information NOAA had. NOAA numbers come from the public archive of SWPC forecasts
            (Zenodo 10.5281/zenodo.16620803).
          </p>
        </Card>
        <Card title="Calibration on the same days">
          <Reliability curves={c.reliability} />
        </Card>
      </div>

      <Card title="Daily forecasts 2023–2024 · red ticks mark days with an M-class or stronger flare">
        <Plot height={300} data={timeline}
          layout={{ yaxis: { range: [0, 1.06], tickformat: '.0%' }, xaxis: { type: 'date', rangeslider: { visible: true, thickness: 0.06, bgcolor: '#0d1730' } }, margin: { l: 48, r: 16, t: 30, b: 20 } }} />
      </Card>
    </div>
  )
}
