import { useApi, pct } from '../api'
import { Card, Loading } from '../components/ui'
import Plot from '../components/Plot'

const STEPS = [
  ['Ingest', '12 GOES satellites (1995–2026), 82k flares, 11k daily sunspot reports'],
  ['Clean & align', 'Quality flags, satellite hand-overs, availability timestamps'],
  ['Features', '45 features: X-ray history, flare history, McIntosh / magnetic class'],
  ['Select & train', '5 candidates compared out-of-fold 2009–2022; monotone LightGBM + logistic regression won'],
  ['Calibrate', 'Isotonic, fitted on out-of-fold years spanning a full solar cycle'],
  ['Verify', 'Held-out 2023–2026: Brier, TSS, reliability vs persistence and NOAA, bootstrap CIs'],
]

const MODEL_NAMES = {
  lgb: 'LightGBM',
  lgb_mono: 'LightGBM, monotone',
  logreg: 'Logistic regression',
  ens_lr_lgb: 'LightGBM + logistic regression',
  ens_lr_mono: 'Monotone LightGBM + logistic regression',
}

const SOURCES = [
  ['GOES XRS 1-minute science data, GOES-8 to 19', 'NOAA NCEI', 'Public domain'],
  ['Composite GOES flare report 1995–present', 'NOAA NCEI', 'Public domain'],
  ['Solar Region Summaries 1996–present', 'NOAA SWPC / NCEI', 'Public domain'],
  ['Live X-rays, flares, regions, probabilities (JSON)', 'NOAA SWPC services', 'Public domain'],
  ['SWPC flare forecast archive 1998–2024', 'Zenodo 10.5281/zenodo.16620803', 'CC-BY-4.0'],
]

export default function Method() {
  const model = useApi('/api/model')
  const imp = useApi('/api/importance')
  const skew = useApi('/api/skewcheck')
  const sel = useApi('/api/selection')
  const top = imp.data ? imp.data.slice(0, 15).reverse() : []

  return (
    <div className="space-y-5">
      <Card title="Pipeline">
        <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
          {STEPS.map(([h, t], k) => (
            <li key={h} className="relative rounded-xl border border-line bg-panel2/60 p-3">
              <div className="text-xs font-bold text-sun">{String(k + 1).padStart(2, '0')}</div>
              <div className="font-bold">{h}</div>
              <div className="mt-1 text-xs leading-snug text-muted">{t}</div>
            </li>
          ))}
        </ol>
        <p className="mt-4 text-sm leading-relaxed text-muted">
          <b className="text-ink">Live:</b> every 60 s the API pulls NOAA SWPC's live feeds and computes the
          <i> same</i> features with the <i>same</i> code used in training (a unit test checks the two match).
          It then predicts, explains with SHAP and stores the forecast. If NOAA is unreachable it serves the last cached data with a stale badge.
        </p>
        {skew.data && (
          <div className="mt-4 grid gap-3 sm:grid-cols-3">
            <div className="rounded-xl border border-low/40 bg-low/5 p-3">
              <div className="label">Live vs archive flux</div>
              <div className="mt-1 text-xl font-extrabold text-low tabular">×{skew.data.flux_ratio_live_over_archive.median.toFixed(3)}</div>
              <div className="text-xs text-muted">median ratio over {skew.data.overlap_minutes.toLocaleString()} overlapping minutes</div>
            </div>
            <div className="rounded-xl border border-low/40 bg-low/5 p-3">
              <div className="label">Worst feature difference</div>
              <div className="mt-1 text-xl font-extrabold text-low tabular">{skew.data.max_level_feature_diff_dex.toFixed(2)} dex</div>
              <div className="text-xs text-muted">same features computed live vs from the archive ({skew.data.n_issue_times} issue times)</div>
            </div>
            <div className="rounded-xl border border-line bg-panel2/60 p-3">
              <div className="label">Feature removed for skew</div>
              <div className="mt-1 text-sm font-bold">X-ray hardness ratio</div>
              <div className="text-xs text-muted">live XRS-A differed from the archive by ~0.4 dex, so we dropped it rather than ship a mismatch</div>
            </div>
          </div>
        )}
      </Card>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="What drives the model (global SHAP importance, test period)">
          {imp.data ? (
            <Plot height={420} data={[{
              type: 'bar', orientation: 'h', x: top.map((d) => d.mean_abs_shap), y: top.map((d) => d.label),
              marker: { color: top.map((d) => (d.feature.startsWith('xr') ? '#ff8a3d' : d.feature.startsWith('fl') ? '#f5c451' : '#5aa9ff')) },
              hovertemplate: '%{y}: %{x:.3f}<extra></extra>',
            }]} layout={{ margin: { l: 170, r: 16, t: 10, b: 36 }, xaxis: { title: { text: 'mean |SHAP| (log-odds)', font: { size: 11 } } } }} />
          ) : <Loading what="importance" error={imp.error} />}
          <div className="mt-2 flex gap-4 text-xs text-muted">
            <span><b style={{ color: '#ff8a3d' }}>■</b> X-ray flux</span>
            <span><b style={{ color: '#f5c451' }}>■</b> flare history</span>
            <span><b style={{ color: '#5aa9ff' }}>■</b> sunspot regions</span>
          </div>
          {sel.data && (
            <div className="mt-6">
              <div className="label mb-2">Model selection · out-of-fold 2009–2022 (test years never used)</div>
              <table className="w-full text-sm tabular">
                <thead>
                  <tr className="text-left text-[11px] uppercase tracking-wider text-muted">
                    <th className="py-1.5 pr-2">Candidate</th><th className="pr-2 text-right">Brier ↓</th>
                    <th className="pr-2 text-right">AUC ↑</th><th className="text-right">TSS ↑</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(MODEL_NAMES).map(([k, name]) => {
                    const r = sel.data.results[k]
                    const chosen = k === sel.data.chosen_model
                    return r && (
                      <tr key={k} className={`border-t border-line/70 ${chosen ? 'bg-sun/10 font-bold' : ''}`}>
                        <td className="py-1.5 pr-2">{name}{chosen && ' ✓'}</td>
                        <td className="pr-2 text-right">{r.brier.toFixed(4)}</td>
                        <td className="pr-2 text-right">{r.auc_per_year_mean.toFixed(3)}</td>
                        <td className="text-right">{r[`tss_per_year_${sel.data.chosen_threshold_rule}`].toFixed(3)}</td>
                      </tr>
                    )
                  })}
                  <tr className="border-t border-line/70 text-muted">
                    <td className="py-1.5 pr-2">Persistence</td><td className="pr-2 text-right">–</td><td className="pr-2 text-right">–</td>
                    <td className="text-right">{sel.data.results.persistence.tss_per_year_fixed.toFixed(3)}</td>
                  </tr>
                </tbody>
              </table>
              <p className="mt-2 text-xs text-muted">
                Each year was predicted by models trained only on earlier years. AUC and TSS are means over years.
                TSS uses the chosen alert rule ({sel.data.chosen_threshold_rule}); a fixed threshold scored {sel.data.results[sel.data.chosen_model].tss_per_year_fixed.toFixed(3)}.
              </p>
            </div>
          )}
        </Card>

        <div className="space-y-5">
          <Card title="Model card">
            {model.data ? (
              <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-sm">
                <dt className="text-muted">Target</dt><dd>≥M1.0 flare peak within {model.data.horizon_h} h</dd>
                <dt className="text-muted">Model</dt><dd>{MODEL_NAMES[model.data.kind] || model.data.kind} (average of probabilities) + isotonic calibration</dd>
                <dt className="text-muted">LightGBM</dt><dd>{model.data.rounds} trees, {model.data.lgb_config.num_leaves} leaves, physics-based monotone constraints</dd>
                <dt className="text-muted">Class imbalance</dt><dd>{model.data.lgb_config.class_weight === 'balanced' ? 'class-weighted loss + recalibration' : 'weighted vs unweighted compared in CV; unweighted + isotonic won'}</dd>
                <dt className="text-muted">Train / validate / test</dt><dd>1996–2021 / {model.data.val_year} / {model.data.test_start.slice(0, 4)}–now</dd>
                <dt className="text-muted">Features</dt><dd>{model.data.n_features}</dd>
                <dt className="text-muted">Alert threshold</dt><dd>{model.data.threshold_rule === 'fixed' ? `${pct(model.data.threshold)} (max TSS on 2022)` : `M-flare rate of the last ${model.data.threshold_rule.replace(/\D/g, '')} days, clipped 5–60%`}</dd>
                <dt className="text-muted">Climatology</dt><dd>{pct(model.data.climatology, 1)} of hours (1996–2021)</dd>
                <dt className="text-muted">MLflow run</dt><dd className="truncate font-mono text-xs">{model.data.mlflow_run_id}</dd>
              </dl>
            ) : <Loading what="model card" error={model.error} />}
          </Card>
          <Card title="Data (all free, no API keys)">
            <ul className="space-y-2 text-sm">
              {SOURCES.map(([a, b, c]) => (
                <li key={a} className="flex items-start justify-between gap-3 border-b border-line/60 pb-2 last:border-0">
                  <span>{a}<br /><span className="text-xs text-muted">{b}</span></span>
                  <span className="shrink-0 rounded bg-low/10 px-2 py-0.5 text-[11px] font-bold text-low">{c}</span>
                </li>
              ))}
            </ul>
          </Card>
          <Card title="Known limitations">
            <ul className="list-disc space-y-1 pl-5 text-sm text-muted">
              <li>Uses whole-Sun X-rays and daily sunspot reports, not magnetogram images, so it can't see regions about to rotate onto the disk.</li>
              <li>Region reports arrive once a day (00:30 UTC). Sunspot features can be up to 24 h old.</li>
              <li>The archive flare list and NOAA's live flare list are produced by slightly different detection pipelines.</li>
            </ul>
          </Card>
        </div>
      </div>
      <p className="text-center text-xs text-muted">Brier = mean squared probability error · TSS = probability of detection − probability of false detection</p>
    </div>
  )
}
