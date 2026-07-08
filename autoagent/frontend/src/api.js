const BASE = '/api'

async function json(res) {
  if (!res.ok) {
    const body = await res.text()
    throw new Error(`${res.status}: ${body.slice(0, 200)}`)
  }
  return res.json()
}

export const api = {
  health: () => fetch(`${BASE}/health`).then(json),
  uploadDataset: (file) => {
    const fd = new FormData()
    fd.append('file', file)
    return fetch(`${BASE}/datasets`, { method: 'POST', body: fd }).then(json)
  },
  startRun: (dataset_path, target) =>
    fetch(`${BASE}/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset_path, target }),
    }).then(json),
  listRuns: () => fetch(`${BASE}/runs`).then(json),
  getRun: (id) => fetch(`${BASE}/runs/${id}`).then(json),
  listArtifacts: (id) => fetch(`${BASE}/runs/${id}/artifacts`).then(json),
  artifactUrl: (id, name) => `${BASE}/runs/${id}/artifacts/${name}`,
}
