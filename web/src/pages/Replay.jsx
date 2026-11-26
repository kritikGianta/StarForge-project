import { useEffect, useMemo, useState } from 'react'
import { useApi, utc } from '../api'
import { Card, Gauge, LevelPill, Loading } from '../components/ui'
import { FluxChart, ProbTimeline } from '../components/charts'
import { Drivers } from '../components/panels'

export default function Replay() {
  const list = useApi('/api/replay')
  const [id, setId] = useState(null)
  const evId = id || list.data?.events?.[0]?.id
  const ev = useApi(evId ? `/api/replay/${evId}` : null)
  const [i, setI] = useState(0)
  const [playing, setPlaying] = useState(false)
  const e = ev.data && ev.data.id === evId ? ev.data : null
  const n = e?.hours.length || 0

  const choose = (k) => { setId(k); setI(0); setPlaying(false) }
  useEffect(() => {
    if (!playing || !n) return
    const t = setInterval(() => setI((k) => (k + 1 >= n ? (setPlaying(false), k) : k + 1)), 120)
    return () => clearInterval(t)
  }, [playing, n])

  const h = e?.hours[Math.min(i, n - 1)]
  const nowT = h?.t
  const pastFlares = useMemo(() => (e && nowT ? e.flares.filter((f) => f.peak <= nowT) : []), [e, nowT])
  const flux = useMemo(() => {
    if (!e || !nowT) return null
    const k = e.flux.t.findIndex((t) => t > nowT)
    const cut = k < 0 ? e.flux.t.length : k
    return { t: e.flux.t.slice(0, cut), xrsb: e.flux.xrsb.slice(0, cut) }
  }, [e, nowT])

  if (!list.data) return <Loading what="replay events" error={list.error} />
  const tl = e ? { t: e.hours.map((x) => x.t), p: e.hours.map((x) => x.p) } : null

  return (
    <div className="space-y-5">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {list.data.events.map((x) => (
          <button key={x.id} onClick={() => choose(x.id)}
            className={`card p-4 text-left transition hover:border-sun/70 ${x.id === evId ? 'border-sun! ring-1 ring-sun/50' : ''}`}>
            <div className="label">{x.when}</div>
            <div className="mt-1 font-bold">{x.title}</div>
            <div className="mt-1 text-xs text-muted">{x.subtitle}</div>
          </button>
        ))}
      </div>

      {!e ? <Loading what="event" error={ev.error} /> : (
        <>
          <Card>
            <div className="flex flex-wrap items-center gap-4">
              <button onClick={() => { if (i >= n - 1) setI(0); setPlaying((p) => !p) }}
                className="rounded-xl bg-sun px-5 py-2 font-bold text-space hover:brightness-110">
                {playing ? '❚❚ Pause' : '▶ Play storm'}
              </button>
              <input type="range" min={0} max={n - 1} value={i} onChange={(x) => { setPlaying(false); setI(+x.target.value) }}
                className="min-w-50 flex-1" aria-label="Replay time" />
              <div className="text-sm font-bold tabular">{utc(nowT)}</div>
            </div>
            <p className="mt-3 text-sm text-muted">{e.description}</p>
          </Card>

          <div className="grid gap-5 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,2fr)]">
            <Card title="Forecast at this hour">
              <div className="flex flex-col items-center">
                <Gauge p={h.p} level={h.level} size={200} />
                <LevelPill level={h.level} />
                <div className={`mt-4 w-full rounded-xl p-3 text-center text-sm ${h.y ? 'bg-severe/15 text-severe' : 'bg-low/10 text-low'}`}>
                  {h.y ? '✔ An M-class or stronger flare followed within 24 h' : 'No M-class flare within 24 h'}
                </div>
              </div>
              <div className="mt-4 label">Why?</div>
              <div className="mt-2"><Drivers drivers={h.drivers} /></div>
            </Card>
            <div className="space-y-5">
              <Card title="X-ray flux as it happened">
                {flux && <FluxChart t={flux.t} xrsb={flux.xrsb} flares={pastFlares} nowLine={nowT}
                  range={[e.flux.t[0], e.flux.t[e.flux.t.length - 1]]} height={280} />}
              </Card>
              <Card title="HelioSentry probability through the storm" right={<span className="text-xs text-muted">red ▼ = M/X flare peak</span>}>
                <ProbTimeline t={tl.t} p={tl.p} events={e.flares} nowLine={nowT} height={240} />
              </Card>
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-4">
            {e.stats.map((s) => (
              <div key={s.label} className="card px-4 py-3">
                <div className="label">{s.label}</div>
                <div className="mt-1 text-xl font-extrabold tabular">{s.value}</div>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  )
}

