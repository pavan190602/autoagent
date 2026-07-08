import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid,
  ResponsiveContainer,
} from 'recharts'

export default function Results({ run, artifacts, artifactUrl }) {
  const sel = run.stages?.model_selection?.data || {}
  const hpo = run.stages?.optimization?.data || {}
  const dep = run.stages?.deployment?.data || {}
  const mon = run.stages?.monitoring?.data || {}
  const fe = run.stages?.feature_engineering?.data || {}

  const finalMetrics = dep.final_holdout_metrics || {}
  const candidates = sel.candidates || []
  const trials = (hpo.trial_history || []).map((t) => ({ trial: t.trial + 1, score: t.value }))
  const psi = Object.entries(mon.feature_psi || {})
    .map(([feature, value]) => ({ feature, value }))
    .sort((a, b) => b.value - a.value)
    .slice(0, 10)

  return (
    <div className="results">
      <div className="panel">
        <h2>Result — {sel.selected} on “{run.dataset_name}”</h2>

        <div className="metric-cards">
          {Object.entries(finalMetrics).map(([k, v]) => (
            <div className="metric-card" key={k}>
              <div className="k">{k.replace('_', ' ')}</div>
              <div className="v">{v}</div>
            </div>
          ))}
          <div className="metric-card">
            <div className="k">features</div>
            <div className="v">{fe.n_features_in} → {fe.n_features_out}</div>
          </div>
          <div className="metric-card">
            <div className="k">drift alerts</div>
            <div className="v">{Object.keys(mon.psi_alerts || {}).length}</div>
          </div>
        </div>

        {candidates.length > 0 && (
          <table className="compare">
            <thead>
              <tr><th>model</th><th>cv {sel.selection_metric}</th><th>± std</th><th>holdout</th><th>train s</th></tr>
            </thead>
            <tbody>
              {candidates.map((c) => (
                <tr key={c.model} className={c.model === sel.selected ? 'winner' : ''}>
                  <td>{c.model}</td>
                  <td>{c.cv_mean}</td>
                  <td>{c.cv_std}</td>
                  <td>{Object.entries(c.holdout).map(([k, v]) => `${k} ${v}`).join(' · ')}</td>
                  <td>{c.train_seconds}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        {trials.length > 0 && (
          <div className="chart-box">
            <div className="chart-title">
              HPO trials ({hpo.sampler}) — baseline {hpo.baseline_cv} → final {hpo.final_cv}
              {hpo.kept_baseline_params ? ' (kept baseline params)' : ''}
            </div>
            <ResponsiveContainer width="100%" height={190}>
              <LineChart data={trials} margin={{ top: 4, right: 12, left: -18, bottom: 0 }}>
                <CartesianGrid stroke="#e5e9e7" strokeDasharray="3 3" />
                <XAxis dataKey="trial" tick={{ fontSize: 11 }} />
                <YAxis domain={['auto', 'auto']} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Line type="monotone" dataKey="score" stroke="#1f4ce0" strokeWidth={2} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}

        {psi.length > 0 && (
          <div className="chart-box">
            <div className="chart-title">
              Feature drift (PSI, train vs holdout) — alert ≥ {mon.thresholds?.alert}, retraining{' '}
              {mon.retraining_recommended ? 'recommended' : 'not needed'}
            </div>
            <ResponsiveContainer width="100%" height={190}>
              <BarChart data={psi} margin={{ top: 4, right: 12, left: -18, bottom: 0 }}>
                <CartesianGrid stroke="#e5e9e7" strokeDasharray="3 3" />
                <XAxis dataKey="feature" tick={{ fontSize: 10 }} interval={0} angle={-20} height={50} textAnchor="end" />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="value" fill="#1f4ce0" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        {(fe.decisions || []).length > 0 && (
          <div className="chart-box">
            <div className="chart-title">Feature engineering decision log</div>
            <ul className="decisions">
              {fe.decisions.map((d, i) => <li key={i}>{d}</li>)}
            </ul>
          </div>
        )}

        {artifacts.length > 0 && (
          <div className="chart-box">
            <div className="chart-title">Deployment artifacts — {dep.run_command}</div>
            <div className="artifact-row">
              {artifacts.map((a) => <a key={a} href={artifactUrl(a)} download>{a}</a>)}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
