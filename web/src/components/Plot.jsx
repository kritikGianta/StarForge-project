import { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

const BASE_LAYOUT = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(0,0,0,0)',
  font: { color: '#c9d4f5', family: 'Inter, Segoe UI, Arial, sans-serif', size: 12 },
  margin: { l: 56, r: 24, t: 10, b: 40 },
  xaxis: { gridcolor: '#1b2a50', zeroline: false, linecolor: '#2a3b6b' },
  yaxis: { gridcolor: '#1b2a50', zeroline: false, linecolor: '#2a3b6b' },
  legend: { orientation: 'h', y: 1.08, x: 0, bgcolor: 'rgba(0,0,0,0)' },
  hoverlabel: { bgcolor: '#0d1730', bordercolor: '#2a3b6b', font: { color: '#e8eeff' } },
}

function merge(a, b) {
  const out = { ...a }
  for (const k of Object.keys(b || {})) {
    out[k] = b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) && a[k] ? { ...a[k], ...b[k] } : b[k]
  }
  return out
}

/** Thin wrapper around Plotly.react (works with React 19). */
export default function Plot({ data, layout, height = 320, config }) {
  const ref = useRef(null)
  useEffect(() => {
    if (!ref.current) return
    Plotly.react(ref.current, data, merge(BASE_LAYOUT, { height, ...layout }), {
      displaylogo: false, responsive: true,
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d', 'toggleSpikelines'],
      ...config,
    })
  }, [data, layout, height, config])
  useEffect(() => {
    const el = ref.current
    return () => el && Plotly.purge(el)
  }, [])
  return <div ref={ref} style={{ width: '100%', height }} />
}
