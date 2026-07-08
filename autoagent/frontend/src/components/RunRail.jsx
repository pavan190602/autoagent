import { useState } from 'react'

const STAGES = [
  { key: 'eda', n: '01', title: 'EDA', agent: 'profiles the dataset' },
  { key: 'feature_engineering', n: '02', title: 'Feature Engineer', agent: 'encoding · scaling · imputation' },
  { key: 'model_selection', n: '03', title: 'Model Selector', agent: 'trains and compares candidates' },
  { key: 'optimization', n: '04', title: 'Optimizer', agent: 'Bayesian hyperparameter tuning' },
  { key: 'deployment', n: '05', title: 'Deploy', agent: 'packages FastAPI + Docker artifacts' },
  { key: 'monitoring', n: '06', title: 'Monitor', agent: 'PSI drift · retraining triggers' },
]

function statusOf(run, key) {
  const s = run.stages?.[key]
  if (!s) return run.status === 'failed' ? 'skipped' : 'pending'
  return s.status // running | done | failed
}

export default function RunRail({ run }) {
  const [open, setOpen] = useState({})
  return (
    <div className="rail">
      {STAGES.map(({ key, n, title, agent }) => {
        const st = statusOf(run, key)
        const info = run.stages?.[key] || {}
        const expandable = st === 'done' && (info.explanation || info.summary)
        return (
          <div key={key} className={`stage ${st}`}>
            <div className="node">{st === 'done' ? '✓' : st === 'failed' ? '✕' : n}</div>
            <div className="stage-body">
              <div className="stage-head">
                <span className="stage-title">{title}</span>
                <span className="stage-agent">{agent}</span>
              </div>
              {info.summary && <div className="stage-summary">{info.summary}</div>}
              {info.error && <div className="stage-error">{info.error}</div>}
              {expandable && (
                <>
                  <button className="toggle" onClick={() => setOpen((o) => ({ ...o, [key]: !o[key] }))}>
                    {open[key] ? 'hide reasoning ▲' : 'show reasoning ▼'}
                  </button>
                  {open[key] && (
                    <div className="stage-expand">
                      <p>{info.explanation}</p>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}
