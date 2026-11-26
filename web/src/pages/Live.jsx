import { useMemo } from 'react'
import { useApi, LEVELS, pct, utc, fluxClass } from '../api'
import { Card, Gauge, LevelPill, Loading } from '../components/ui'
import { FluxChart, ProbTimeline } from '../components/charts'
import { Drivers, SunDisk, Watchlist } from '../components/panels'

export default function Live() {
  const now = useApi('/api/now', 60_000)
  const flux = useApi('/api/flux?hours=72', 60_000)
  const hist = useApi('/api/history?days=30', 300_000)
  const s = now.data

  const mFlares = useMemo(() => {
    if (!s) return []
    return s.recent_flares.filter((f) => f.flux >= 1e-5)
  }, [s])

  if (!s) return <Loading what="the live forecast" error={now.error} />
  const L = LEVELS[s.level]

  return (
    <div className="space-y-5">
      {s.stale && (
        <div className="card border-moderate/60 px-4 py-2 text-sm text-moderate">
          ⚠ NOAA feed unreachable ({s.stale_sources.join(', ')}). Showing the last cached data. The forecast is still valid for its issue time.
        </div>
      )}

      {/* ---- hero row */}
      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)_minmax(0,1fr)]">
        <Card title="Chance of an M-class or stronger flare · next 24 h">
          <div className="flex flex-col items-center gap-4 sm:flex-row sm:items-center">
            <Gauge p={s.probability} level={s.level} />
            <div className="space-y-3">
              <LevelPill level={s.level} big />
              <p className="max-w-[16rem] text-sm leading-relaxed text-ink/90">{L.note}</p>
              <div className="text-xs text-muted">
                Issued {utc(s.issued)}<br />Valid until {utc(s.valid_until)}
              </div>
            </div>
          </div>
        </Card>

        <Card title="Sun right now">
          <div className="flex items-baseline gap-3">
            <div className="text-5xl font-extrabold tabular" style={{ color: s.flux_now >= 1e-5 ? '#ff4d6d' : '#ff8a3d' }}>{s.flux_class}</div>
            <div className="text-sm text-muted">X-ray level<br />{s.flux_now.toExponential(2)} W/m²</div>
          </div>
          <dl className="mt-4 grid grid-cols-2 gap-3 text-sm">
            <div><dt className="text-muted text-xs">Peak, last 24 h</dt><dd className="font-bold tabular">{fluxClass(s.flux_max_24h)}</dd></div>
            <div><dt className="text-muted text-xs">Data age</dt><dd className="font-bold tabular">{Math.max(0, Math.round(s.data_age_min))} min</dd></div>
            <div><dt className="text-muted text-xs">Regions on disk</dt><dd className="font-bold tabular">{s.regions.length}</dd></div>
            <div><dt className="text-muted text-xs">Region report</dt><dd className="font-bold tabular">{utc(s.srs_issued, false)}</dd></div>
          </dl>
          <div className="mt-4">
            <div className="label mb-1.5">Recent flares (C and above)</div>
            <div className="flex flex-wrap gap-1.5">
              {s.recent_flares.slice(0, 8).map((f) => (
                <span key={f.peak} title={utc(f.peak)}
                  className={`rounded-md px-2 py-0.5 text-xs font-bold tabular ${f.flux >= 1e-5 ? 'bg-severe/20 text-severe' : 'bg-line text-ink/90'}`}>
                  {f.cls}
                </span>
              ))}
              {!s.recent_flares.length && <span className="text-xs text-muted">none in the last 7 days</span>}
            </div>
          </div>
        </Card>

        <Card title="Second opinion · NOAA SWPC">
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-xl bg-sun/10 p-3">
              <div className="text-xs text-muted">HelioSentry</div>
              <div className="text-3xl font-extrabold text-sun tabular">{pct(s.probability)}</div>
              <div className="text-[11px] text-muted">next 24 h, updated every minute</div>
            </div>
            <div className="rounded-xl bg-sky/10 p-3">
              <div className="text-xs text-muted">NOAA forecaster</div>
              <div className="text-3xl font-extrabold text-sky tabular">{pct(s.noaa.m_today)}</div>
              <div className="text-[11px] text-muted">today, issued daily 22:00 UTC</div>
            </div>
          </div>
          <p className="mt-3 text-xs leading-relaxed text-muted">
            NOAA's human forecasters issue one M-class probability per day. HelioSentry updates every minute
            and explains every number. See <b className="text-ink">vs NOAA</b> for the head-to-head record on 2023–2024.
          </p>
          <div className="mt-3 flex items-center justify-between">
            <span className="label">Yes / no alert</span>
            <span className={`rounded-md px-2 py-0.5 text-xs font-extrabold ${s.alert ? 'bg-severe/20 text-severe' : 'bg-low/15 text-low'}`}>
              {s.alert ? 'ALERT' : 'NO ALERT'}
            </span>
          </div>
          <p className="mt-1 text-xs text-muted">
            Alert when P ≥ <b className="text-ink">{pct(s.threshold)}</b>
            {s.threshold_rule && s.threshold_rule !== 'fixed'
              ? <>, the M-flare rate of the last {s.threshold_rule.replace(/\D/g, '')} days. For a calibrated forecast this maximises TSS, and it adapts as the solar cycle rises and falls.</>
              : <>, the value that maximised TSS on 2022.</>}
          </p>
        </Card>
      </div>

      {/* ---- flux */}
      <Card title="GOES X-ray flux · last 72 h" right={<span className="text-xs text-muted">NOAA SWPC primary GOES · 1-min</span>}>
        {flux.data ? (
          <FluxChart t={flux.data.t} xrsb={flux.data.xrsb} xrsa={flux.data.xrsa}
            flares={mFlares.filter((f) => f.peak >= flux.data.t[0])}
            range={[flux.data.t[0], flux.data.t[flux.data.t.length - 1]]} />
        ) : <Loading what="flux" error={flux.error} />}
      </Card>

      {/* ---- why + regions */}
      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)]">
        <Card title="Why this forecast?" right={<span className="text-xs text-muted">SHAP · compared with an average hour since 1996</span>}>
          <Drivers drivers={s.drivers} />
        </Card>
        <Card title="Active-region watchlist" right={<span className="text-xs text-muted">NOAA region report {utc(s.srs_issued)}</span>}>
          <div className="flex flex-col items-center gap-5 md:flex-row md:items-start">
            <SunDisk regions={s.regions} />
            <div className="w-full min-w-0 flex-1"><Watchlist regions={s.regions} /></div>
          </div>
        </Card>
      </div>

      {/* ---- track record */}
      <Card title="Track record · last 30 days" right={<span className="text-xs text-muted">hourly forecasts vs flares that actually happened</span>}>
        {hist.data ? (
          <ProbTimeline t={hist.data.archive.t} p={hist.data.archive.p} baseline={hist.data.archive.persistence}
            events={hist.data.m_flares} />
        ) : <Loading what="history" error={hist.error} />}
      </Card>
    </div>
  )
}
