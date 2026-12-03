import React, { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './style.css'

const initialClaim = {
  policy_type: 'auto',
  incident_type: 'collision',
  incident_description: 'A vehicle was hit in a parking lot; the rear bumper needs repair.',
  claim_amount: 2400,
  deductible: 500,
  policy_active: true,
  days_since_incident: 3,
}

const incidentOptions = {
  auto: [['collision', 'Collision'], ['theft', 'Theft']],
  home: [['water_damage', 'Water damage'], ['theft', 'Theft']],
  health: [['medical_visit', 'Medical visit']],
}

const presets = [
  { label: 'Routine claim', value: initialClaim },
  { label: 'Manual review', value: { ...initialClaim, incident_type: 'theft', incident_description: 'The vehicle was stolen overnight from a residential parking area.', claim_amount: 8000 } },
  { label: 'Inactive policy', value: { ...initialClaim, policy_active: false } },
]

const theftReviewClaim = {
  ...initialClaim,
  incident_type: 'theft',
  incident_description: 'The vehicle was stolen overnight from a residential parking area.',
  claim_amount: 8000,
  days_since_incident: 2,
}
const reviewStorageKey = 'insurance-trace-lab-review-thread'

function App() {
  const [claim, setClaim] = useState(initialClaim)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [health, setHealth] = useState(null)
  const [review, setReview] = useState(null)
  const [reviewBusy, setReviewBusy] = useState(false)
  const [reviewLoading, setReviewLoading] = useState(false)
  const [reviewError, setReviewError] = useState('')
  const [reviewComment, setReviewComment] = useState('')

  useEffect(() => {
    fetch('/api/health').then(r => r.json()).then(setHealth).catch(() => setHealth(null))
    const savedThread = localStorage.getItem(reviewStorageKey)
    if (savedThread) {
      setReviewLoading(true)
      fetch(`/api/reviews/${savedThread}`)
        .then(async response => {
          if (response.status === 404) {
            localStorage.removeItem(reviewStorageKey)
            return null
          }
          if (!response.ok) throw new Error('Could not restore the saved review.')
          return response.json()
        })
        .then(data => { if (data) setReview(data) })
        .catch(error => setReviewError(error.message))
        .finally(() => setReviewLoading(false))
    }
  }, [])

  function update(name, value) {
    setClaim(previous => ({ ...previous, [name]: value }))
    setResult(null)
    setError('')
  }

  function selectPolicy(policyType) {
    setClaim(previous => ({ ...previous, policy_type: policyType, incident_type: incidentOptions[policyType][0][0] }))
    setResult(null)
    setError('')
  }

  async function runClaim(event) {
    event.preventDefault()
    setBusy(true)
    setError('')
    setResult(null)
    try {
      const response = await fetch('/api/claims/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...claim,
          claim_amount: Number(claim.claim_amount),
          deductible: Number(claim.deductible),
          days_since_incident: Number(claim.days_since_incident),
        }),
      })
      const data = await response.json()
      if (!response.ok) {
        const detail = Array.isArray(data.detail) ? data.detail.map(item => item.msg).join('; ') : data.detail
        throw new Error(detail || 'The workflow could not finish.')
      }
      setResult(data)
    } catch (caught) {
      setError(caught.message || 'The workflow could not finish.')
    } finally {
      setBusy(false)
    }
  }

  async function startReview() {
    setReviewBusy(true)
    setReviewError('')
    try {
      const response = await fetch('/api/reviews/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(theftReviewClaim),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'The review could not start.')
      localStorage.setItem(reviewStorageKey, data.thread_id)
      setReview(data)
      setReviewComment('')
    } catch (error) {
      setReviewError(error.message || 'The review could not start.')
    } finally {
      setReviewBusy(false)
    }
  }

  async function resumeReview(decision) {
    if (!review?.thread_id) return
    setReviewBusy(true)
    setReviewError('')
    try {
      const response = await fetch(`/api/reviews/${review.thread_id}/resume`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ decision, comment: reviewComment }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'The review could not resume.')
      setReview(data)
    } catch (error) {
      setReviewError(error.message || 'The review could not resume.')
    } finally {
      setReviewBusy(false)
    }
  }

  const configured = health?.model_configured && health?.langfuse_configured
  const money = value => Number(value || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })

  return <div className="site">
    <header className="topbar">
      <div className="brand"><span className="brand-mark">✳</span><span>Northstar <strong>Claims Lab</strong></span></div>
      <div className="top-status"><span className={'status-dot ' + (configured ? 'online' : '')} />{configured ? 'INTEGRATIONS CONFIGURED' : 'LOCAL TRACE SANDBOX'}</div>
    </header>

    <main>
      <section className="hero">
        <div className="hero-copy">
          <div className="eyebrow">INSURANCE WORKFLOW · OBSERVABILITY LAB</div>
          <h1>One claim.<br/><em>Every step visible.</em></h1>
          <p>Send a sample insurance claim through LangGraph. The decision follows simple rules, while <strong>{health?.model || 'the configured model'}</strong> drafts the case note. Open the trace to inspect each step and model call in Langfuse.</p>
          <div className="system-line"><span>LangGraph</span><b>→</b><span>LiteLLM / {health?.model || 'model'}</span><b>→</b><span>Langfuse</span></div>
        </div>
        <div className="hero-art" aria-hidden="true"><span className="orbit orbit-one"/><span className="orbit orbit-two"/><div className="art-card"><span>CLAIM FILE</span><strong>01 / 03</strong><i>✳</i></div><div className="art-label">TRACE READY <span>↗</span></div></div>
      </section>

      <div className="content-grid">
        <section className="card input-card">
          <div className="card-heading"><div className="number">01</div><div><h2>Claim intake</h2><p>Choose a scenario or edit the details.</p></div></div>
          <div className="presets" aria-label="Sample scenarios">{presets.map(preset => <button key={preset.label} type="button" onClick={() => { setClaim(preset.value); setResult(null); setError('') }}>{preset.label}</button>)}</div>
          <form onSubmit={runClaim}>
            <div className="field-grid">
              <label className="field">Policy type<select value={claim.policy_type} onChange={event => selectPolicy(event.target.value)}><option value="auto">Auto</option><option value="home">Home</option><option value="health">Health</option></select></label>
              <label className="field">Incident<select value={claim.incident_type} onChange={event => update('incident_type', event.target.value)}>{incidentOptions[claim.policy_type].map(([value, label]) => <option value={value} key={value}>{label}</option>)}</select></label>
            </div>
            <label className="field">What happened?<textarea value={claim.incident_description} onChange={event => update('incident_description', event.target.value)} minLength="10" maxLength="2000" rows="3" required /></label>
            <div className="field-grid">
              <label className="field">Claim amount <small>USD</small><input type="number" min="1" max="100000" step="0.01" value={claim.claim_amount} onChange={event => update('claim_amount', event.target.value)} required /></label>
              <label className="field">Deductible <small>USD</small><input type="number" min="0" max="100000" step="0.01" value={claim.deductible} onChange={event => update('deductible', event.target.value)} required /></label>
            </div>
            <div className="field-grid last-fields">
              <label className="field">Days since incident<input type="number" min="0" max="365" value={claim.days_since_incident} onChange={event => update('days_since_incident', event.target.value)} required /></label>
              <label className="check-field"><input type="checkbox" checked={claim.policy_active} onChange={event => update('policy_active', event.target.checked)} /><span><strong>Policy active</strong><small>Disable to test early decline</small></span></label>
            </div>
            <button className="run-button" disabled={busy}>{busy ? 'Running workflow…' : 'Run claim workflow'}<span>↗</span></button>
          </form>
        </section>

        <section className="card output-card">
          <div className="card-heading"><div className="number pale">02</div><div><h2>Decision & trace</h2><p>Inspect the result from this run.</p></div></div>
          {error && <div className="error" role="alert">{error}</div>}
          {result ? <div className="result">
            <div className={'decision ' + result.status}><span>WORKFLOW DECISION</span><strong>{result.status.replace('_', ' ')}</strong><p>{result.reason}</p><div>Estimated payout <b>${money(result.payout_estimate)}</b></div></div>
            <div className="section-label">AI CASE NOTE <span>{result.model} via {result.provider}</span></div>
            <blockquote>{result.case_note}</blockquote>
            <div className="section-label">GRAPH EXECUTION <span>{result.steps.length} steps</span></div>
            <ol className="step-list">{result.steps.map((step, index) => <li key={index}><span>{String(index + 1).padStart(2, '0')}</span>{step}<b>✓</b></li>)}</ol>
            <div className="trace-panel"><span className="trace-glyph">⌁</span><div><strong>Langfuse trace captured</strong><small>{result.trace_id}</small></div></div>
            {result.trace_url && <a className="trace-link" href={result.trace_url} target="_blank" rel="noreferrer">Open trace in Langfuse <span>↗</span></a>}
          </div> : <div className="empty"><div className="empty-glyph">⌁</div><h3>Your trace starts here</h3><p>Run a sample claim to see its decision, AI case note, and a direct link to the full Langfuse trace.</p><div className="empty-flow"><span>Claim</span><b>→</b><span>Graph</span><b>→</b><span>Model</span><b>→</b><span>Trace</span></div></div>}
        </section>
      </div>
      <section className="card review-lab" aria-labelledby="review-title">
        <div className="card-heading"><div className="number">03</div><div><h2 id="review-title">Human review checkpoint</h2><p>High-value theft claim · nested LangGraph review · SQLite state</p></div></div>
        <div className="review-grid">
          <div>
            <p className="review-intro">Run a second sample use case. Qwen drafts the theft case note, then the review subgraph pauses for your decision. The thread can be restored after a page or API restart.</p>
            <div className="review-flow"><span>Draft note</span><b>→</b><span>Review subgraph</span><b>→</b><span>Interrupt</span><b>→</b><span>Resume</span></div>
            <div className="review-sample"><strong>Sample claim</strong><span>Auto theft · $8,000 claim · $500 deductible</span></div>
            <button type="button" className="run-button review-start" disabled={reviewBusy || reviewLoading} onClick={startReview}>{reviewBusy && !review ? 'Starting review…' : review ? 'Start another review' : 'Start theft review'}<span>↗</span></button>
            {review?.thread_id && <p className="review-thread">SQLite thread <code>{review.thread_id}</code></p>}
          </div>
          <div className="review-result">
            {reviewError && <div className="error" role="alert">{reviewError}</div>}
            {reviewLoading ? <p className="review-empty">Restoring the saved SQLite checkpoint…</p> : !review ? <p className="review-empty">Start the sample to see where the graph pauses and continue it with your decision.</p> : <>
              <div className={'review-phase ' + review.phase}>{review.phase === 'awaiting_review' ? 'PAUSED · AWAITING ADJUSTER' : 'REVIEW COMPLETED'}</div>
              {review.phase === 'awaiting_review' ? <>
                <p className="review-question">{review.review_packet?.question}</p>
                <p className="review-detail">Potential sample payout after deductible: <strong>${money(review.review_packet?.potential_payout)}</strong></p>
                <blockquote>{review.case_note}</blockquote>
                <label className="field review-comment">Reviewer comment <small>Optional, sample data only</small><textarea value={reviewComment} maxLength="500" rows="2" onChange={event => setReviewComment(event.target.value)} placeholder="Add a short reason for your choice" /></label>
                <div className="review-actions"><button type="button" disabled={reviewBusy} onClick={() => resumeReview('approve')}>Approve sample</button><button type="button" disabled={reviewBusy} onClick={() => resumeReview('decline')}>Decline sample</button></div>
              </> : <>
                <div className={'decision ' + review.status}><span>SAMPLE ADJUSTER DECISION</span><strong>{review.status.replace('_', ' ')}</strong><p>{review.reason}</p><div>Estimated payout <b>${money(review.payout_estimate)}</b></div></div>
                {review.reviewer_comment && <p className="review-detail">Reviewer comment: {review.reviewer_comment}</p>}
                <div className="section-label">GRAPH EXECUTION <span>{review.steps.length} steps</span></div>
                <ol className="step-list">{review.steps.map((step, index) => <li key={index}><span>{String(index + 1).padStart(2, '0')}</span>{step}<b>✓</b></li>)}</ol>
              </>}
              <div className="review-traces">{review.start_trace_url && <a href={review.start_trace_url} target="_blank" rel="noreferrer">Open paused trace ↗</a>}{review.resume_trace_url && <a href={review.resume_trace_url} target="_blank" rel="noreferrer">Open resumed trace ↗</a>}</div>
            </>}
          </div>
        </div>
      </section>
      <footer><span>Northstar Claims Lab</span><span>Sample decisions for integration testing only</span><span>React · FastAPI · LangGraph</span></footer>
    </main>
  </div>
}

createRoot(document.getElementById('root')).render(<App />)

