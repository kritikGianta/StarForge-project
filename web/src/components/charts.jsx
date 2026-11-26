import { useMemo } from 'react'
import Plot from './Plot'
import { LEVELS } from '../api'

const BANDS = [
  ['A', 1e-8, 1e-7], ['B', 1e-7, 1e-6], ['C', 1e-6, 1e-5], ['M', 1e-5, 1e-4], ['X', 1e-4, 1e-2],
]

/** GOES X-ray flux on a log axis with flare-class bands. */
export function FluxChart({ t, xrsb, xrsa, flares = [], nowLine, height = 320, range }) {
  const data = useMemo(() => {
    const d = [
      {
        x: t, y: xrsb, type: 'scattergl', mode: 'lines', name: 'GOES 0.1–0.8 nm',
        line: { color: '#ff8a3d', width: 1.6 },
        hovertemplate: '%{x|%d %b %H:%M} UTC<br>%{y:.2e} W/m²<extra></extra>',
      },
    ]
    if (xrsa) d.push({
      x: t, y: xrsa, type: 'scattergl', mode: 'lines', name: '0.05–0.4 nm',
      line: { color: '#5aa9ff', width: 1 }, opacity: 0.7, hoverinfo: 'skip',
    })
    if (flares.length) d.push({
      x: flares.map((f) => f.peak), y: flares.map((f) => f.flux), type: 'scatter', mode: 'markers+text',
      text: flares.map((f) => f.cls), textposition: 'top center', textfont: { size: 10, color: '#ffd7b8' },
      marker: { symbol: 'star', size: 9, color: '#f5c451', line: { color: '#060b1a', width: 1 } },
      name: 'M/X flares', hovertemplate: '%{text} at %{x|%d %b %H:%M}<extra></extra>',
    })
    return d
  }, [t, xrsb, xrsa, flares])

  const layout = useMemo(() => ({
    yaxis: { type: 'log', range: [-8.6, -2.8], title: { text: 'W/m²', font: { size: 11 } }, exponentformat: 'power', gridcolor: '#16244a' },
    xaxis: { type: 'date', range },
    showlegend: true,
    shapes: [
      ...BANDS.map(([, lo, hi], i) => ({
        type: 'rect', xref: 'paper', x0: 0, x1: 1, y0: lo, y1: hi, line: { width: 0 },
        fillcolor: i % 2 ? 'rgba(255,255,255,0.025)' : 'rgba(0,0,0,0)', layer: 'below',
      })),
      { type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 1e-5, y1: 1e-5, line: { color: '#ff8a3d', width: 1, dash: 'dot' } },
      { type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 1e-4, y1: 1e-4, line: { color: '#ff4d6d', width: 1, dash: 'dot' } },
      ...(nowLine ? [{ type: 'line', yref: 'paper', y0: 0, y1: 1, x0: nowLine, x1: nowLine, line: { color: '#e8eeff', width: 1.5, dash: 'dash' } }] : []),
    ],
    annotations: BANDS.map(([l, lo, hi]) => ({
      xref: 'paper', x: 1.0, xanchor: 'left', y: Math.log10(Math.sqrt(lo * Math.min(hi, 1e-3))), yref: 'y',
      text: `<b>${l}</b>`, showarrow: false, font: { color: l === 'M' ? '#ff8a3d' : l === 'X' ? '#ff4d6d' : '#7f8fbf', size: 12 },
    })),
    margin: { l: 56, r: 28, t: 24, b: 36 },
  }), [nowLine, range])

  return <Plot data={data} layout={layout} height={height} />
}

/** Probability over time with level bands and observed M-flare markers. */
export function ProbTimeline({ t, p, events = [], baseline, baselineName = 'Persistence', nowLine, height = 260, extra = [] }) {
  const data = useMemo(() => {
    const d = [{
      x: t, y: p, type: 'scatter', mode: 'lines', name: 'HelioSentry P(M+ in 24 h)',
      line: { color: '#ff8a3d', width: 2 }, fill: 'tozeroy', fillcolor: 'rgba(255,138,61,0.10)',
      hovertemplate: '%{x|%d %b %H:%M} UTC<br>P = %{y:.0%}<extra></extra>',
    }]
    if (baseline) d.push({
      x: t, y: baseline, type: 'scatter', mode: 'lines', name: baselineName,
      line: { color: '#8b9bc6', width: 1.2, dash: 'dot' }, hoverinfo: 'skip',
    })
    d.push(...extra)
    if (events.length) d.push({
      x: events.map((e) => e.peak), y: events.map(() => 1.02), type: 'scatter', mode: 'markers',
      marker: { symbol: 'triangle-down', size: 10, color: '#ff4d6d' }, name: 'M/X flare occurred',
      text: events.map((e) => e.cls), hovertemplate: '%{text} at %{x|%d %b %H:%M}<extra></extra>',
    })
    return d
  }, [t, p, events, baseline, baselineName, extra])
  const layout = useMemo(() => ({
    yaxis: { range: [0, 1.08], tickformat: '.0%', gridcolor: '#16244a' },
    xaxis: { type: 'date' },
    shapes: [
      ...[[0, 0.1, 'LOW'], [0.1, 0.3, 'MODERATE'], [0.3, 0.6, 'HIGH'], [0.6, 1, 'SEVERE']].map(([a, b, l]) => ({
        type: 'rect', xref: 'paper', x0: 0, x1: 1, y0: a, y1: b, line: { width: 0 },
        fillcolor: `${LEVELS[l].color}0d`, layer: 'below',
      })),
      ...(nowLine ? [{ type: 'line', yref: 'paper', y0: 0, y1: 1, x0: nowLine, x1: nowLine, line: { color: '#e8eeff', width: 1.5, dash: 'dash' } }] : []),
    ],
    margin: { l: 48, r: 16, t: 24, b: 36 },
  }), [nowLine])
  return <Plot data={data} layout={layout} height={height} />
}

/** Reliability diagram: forecast probability vs observed frequency. */
export function Reliability({ curves, height = 340 }) {
  const colors = { HelioSentry: '#ff8a3d', 'NOAA SWPC': '#5aa9ff', Persistence: '#8b9bc6', 'Logistic regression': '#3ddc97' }
  const data = [
    { x: [0, 1], y: [0, 1], mode: 'lines', line: { color: '#4b5b88', dash: 'dash', width: 1 }, name: 'Perfect calibration', hoverinfo: 'skip' },
    ...Object.entries(curves).map(([name, rows]) => {
      const r = rows.filter((b) => b.n >= 30)
      return {
        x: r.map((b) => b.p_mean), y: r.map((b) => b.y_rate), mode: 'lines+markers', name,
        line: { color: colors[name] || '#f5c451', width: 2 },
        marker: { size: r.map((b) => Math.min(16, 5 + Math.sqrt(b.n) / 6)) },
        text: r.map((b) => b.n), hovertemplate: `${name}<br>forecast %{x:.0%} → observed %{y:.0%}<br>n=%{text}<extra></extra>`,
      }
    }),
  ]
  const layout = {
    xaxis: { range: [0, 1], tickformat: '.0%', title: { text: 'Forecast probability', font: { size: 11 } } },
    yaxis: { range: [0, 1], tickformat: '.0%', title: { text: 'Observed frequency', font: { size: 11 } } },
    margin: { l: 56, r: 16, t: 30, b: 48 },
  }
  return <Plot data={data} layout={layout} height={height} />
}
