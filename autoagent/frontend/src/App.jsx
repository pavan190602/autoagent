import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import RunRail from './components/RunRail'
import Results from './components/Results'

const POLL_MS = 2000

export default function App() {
  const [health, setHealth] = useState(null)
  const [dataset, setDataset] = useState(null)   // {path, filename, columns}
  const [target, setTarget] = useState('')
  const [runs, setRuns] = useState([])
  const [selected, setSelected] = useState(null) // run id
  const [run, setRun] = useState(null)           // full run detail
  const [artifacts, setArtifacts] = useState([])
  const [error, setError] = useState('')
  const [launching, setLaunching] = useState(false)
  const fileRef = useRef(null)

  useEffect(() => { api.health().then(setHealth).catch(() => {}) }, [])

  const refreshRuns = useCallback(() => {
    api.listRuns().then(setRuns).catch(() => {})
  }, [])
  useEffect(() => { refreshRuns() }, [refreshRuns])

  // Poll the selected run while it's live
  useEffect(() => {
    if (!selected) return
    let stop = false
    const tick = async () => {
      try {
        const r = await api.getRun(selected)
        if (stop) return
        setRun(r)
        if (r.status === 'completed') {
          const a = await api.listArtifacts(selected)
          if (!stop) setArtifacts(a.artifacts || [])
        }
        if (r.status === 'queued' || r.status === 'running') {
          setTimeout(tick, POLL_MS)
        } else {
          refreshRuns()
        }
      } catch (e) {
        if (!stop) setError(String(e.message || e))
      }
    }
    setArtifacts([])
    tick()
    return () => { stop = true }
  }, [selected, refreshRuns])

  const onFile = async (file) => {
    setError('')
    if (!file) return
    try {
      const up = await api.uploadDataset(file)
      setDataset(up)
      setTarget(up.columns[up.columns.length - 1] || '')
    } catch (e) {
      setError(`Upload failed — ${e.message}`)
    }
  }

  const launch = async () => {
    if (!dataset || !target) return
    setLaunching(true); setError('')
    try {
      const r = await api.startRun(dataset.path, target)
      setSelected(r.run_id)
      refreshRuns()
    } catch (e) {
      setError(`Could not start run — ${e.message}`)
    } finally {
      setLaunching(false)
    }
  }

  return (
    <div className="shell">
      <header className="top">
        <span className="brand">AutoAgent<span className="dot">.</span></span>
        <span className="tagline">autonomous ML engineering — 6 agents, one pipeline</span>
        {health && (
          <span className="health">
            queue <b>{health.queue}</b> · llm <b>{health.llm ? 'on' : 'fallback'}</b>
          </span>
        )}
      </header>

      {error && <div className="error-banner">{error}</div>}

      <div className="grid">
        <aside>
          <div className="panel">
            <h2>New run</h2>
            <label
              className="drop"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => { e.preventDefault(); onFile(e.dataTransfer.files[0]) }}
            >
              Drop a CSV here or click to browse
              <input ref={fileRef} type="file" accept=".csv" onChange={(e) => onFile(e.target.files[0])} />
              {dataset && <div className="filename">{dataset.filename} · {dataset.columns.length} columns</div>}
            </label>

            {dataset && (
              <label className="field">
                Target column — what the model predicts
                <select value={target} onChange={(e) => setTarget(e.target.value)}>
                  {dataset.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </label>
            )}

            <button className="launch" disabled={!dataset || !target || launching} onClick={launch}>
              {launching ? 'Starting…' : 'Run the pipeline'}
            </button>
          </div>

          <div className="panel history">
            <h2>Run history</h2>
            {runs.length === 0 && <div className="empty">No runs yet — upload a CSV to start.</div>}
            {runs.map((r) => (
              <button
                key={r.id}
                className={`history-item ${selected === r.id ? 'selected' : ''}`}
                onClick={() => setSelected(r.id)}
              >
                <span className="name">{r.dataset_name} → {r.target}</span>
                <span className={`pill ${r.status}`}>{r.status}</span>
              </button>
            ))}
          </div>
        </aside>

        <main>
          <div className="panel">
            <h2>Pipeline trace</h2>
            {!run && <div className="empty">Select a run, or launch a new one to watch the agents work.</div>}
            {run && <RunRail run={run} />}
          </div>
          {run && run.status === 'completed' && (
            <Results run={run} artifacts={artifacts} artifactUrl={(n) => api.artifactUrl(run.id, n)} />
          )}
        </main>
      </div>
    </div>
  )
}
