import { CheckCircle2, FileText, Play, RotateCcw, Search } from 'lucide-react';
import { useState } from 'react';
import type { ModelInfo } from '../../pages/Module2';
import { request } from '../../services/api';

type Candidate = {
  token_id: number;
  token: string;
  logit: number;
  probability: number;
};

type NextTokenResponse = {
  model: string;
  language_scope: string;
  prompt: string;
  temperature: number;
  top_k: number;
  vocab_size: number;
  candidates: Candidate[];
};

type StepResponse = {
  model: string;
  chosen_token_id: number;
  chosen_token: string;
  chosen_display: string;
  chosen_probability: number;
  updated_text: string;
  candidates: Candidate[];
};

type StepRecord = {
  token: string;
  display: string;
  prob: number;
};

type NextTokenViewerProps = {
  gptStatus?: ModelInfo | null;
  statusError?: string;
  onRefreshStatus?: () => void;
  onGptSuccess?: (modelId: string) => void;
  onGptFailure?: (errorMessage: string) => void;
};

export default function NextTokenViewer({
  gptStatus,
  statusError,
  onRefreshStatus,
  onGptSuccess,
  onGptFailure,
}: NextTokenViewerProps) {
  const [prompt, setPrompt] = useState(
    'The Transformer architecture changed natural language processing because',
  );
  const [currentText, setCurrentText] = useState(prompt);
  const [topK, setTopK] = useState(5);
  const [temperature, setTemperature] = useState(1.0);
  const [strategy, setStrategy] = useState<'greedy' | 'temperature' | 'top_k' | 'top_p'>(
    'temperature',
  );
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [steps, setSteps] = useState<StepRecord[]>([]);
  const [meta, setMeta] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const isReady = Boolean(gptStatus?.ready);
  const modelName = gptStatus?.id ?? 'distilgpt2';
  const deviceLabel = (gptStatus?.device ?? 'cpu').toUpperCase();
  const langLabel = gptStatus?.language_scope ?? 'English-focused';

  async function inspectDistribution() {
    setLoading(true);
    setError('');
    try {
      const res = await request<NextTokenResponse>('/module2/next-token', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: currentText, top_k: topK, temperature }),
      });
      setCandidates(res.candidates);
      setMeta(`${res.model} · vocab ${res.vocab_size.toLocaleString()} · ${res.language_scope}`);
      setError('');
      onGptSuccess?.(res.model);
    } catch (err) {
      const msg = String(err);
      setError(msg);
      if (onGptFailure) onGptFailure(msg);
      else onRefreshStatus?.();
    } finally {
      setLoading(false);
    }
  }

  async function runOneStep() {
    setLoading(true);
    setError('');
    try {
      const res = await request<StepResponse>('/module2/generate/step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: currentText,
          strategy,
          temperature,
          top_k: topK,
          top_p: 0.9,
          top_n_candidates: topK,
        }),
      });
      setCurrentText(res.updated_text);
      setCandidates(res.candidates);
      setSteps((prev) => [
        ...prev,
        { token: res.chosen_token, display: res.chosen_display, prob: res.chosen_probability },
      ]);
      setMeta(`${res.model} · step ${steps.length + 1} chose "${res.chosen_display}"`);
      setError('');
      onGptSuccess?.(res.model);
    } catch (err) {
      const msg = String(err);
      setError(msg);
      if (onGptFailure) onGptFailure(msg);
      else onRefreshStatus?.();
    } finally {
      setLoading(false);
    }
  }

  function reset() {
    setCurrentText(prompt);
    setSteps([]);
    setCandidates([]);
    setError('');
    setMeta('');
  }

  const maxProb = Math.max(...candidates.map((c) => c.probability), 0.0001);

  return (
    <section className="m2-nt-section">
      <div className="m2-nt-heading-row">
        <h2 className="m2-nt-heading">Next-token probability viewer &amp; autoregressive stepping</h2>
        <div
          className={`m2-nt-status-pill ${isReady ? 'ready' : 'not-ready'}`}
          title={
            isReady
              ? `${modelName} loaded/ready on ${deviceLabel}`
              : statusError
                ? 'Backend status unreachable'
                : gptStatus?.detail ?? 'Model not ready'
          }
          aria-live="polite"
        >
          <span className={`m2-status-dot ${isReady ? 'ready' : 'not-ready'}`} />
          <span>
            {modelName} · {deviceLabel} · {langLabel} ·{' '}
            <strong className={isReady ? 'm2-ready-txt' : 'm2-not-ready-txt'}>
              {isReady ? 'READY' : 'NOT READY'}
            </strong>
          </span>
        </div>
      </div>

      {!isReady && (
        <p className="m2-error" style={{ margin: 0 }}>
          {statusError
            ? 'Could not reach /api/module2/status.'
            : gptStatus?.detail ?? `${modelName} is not currently ready for inference.`}
        </p>
      )}

      <div className="m2-nt-card">
        <label className="m2-field-label" htmlFor="m2-prompt-input">
          Prompt
        </label>
        <textarea
          id="m2-prompt-input"
          className="m2-nt-prompt"
          value={prompt}
          onChange={(e) => {
            setPrompt(e.target.value);
            if (steps.length === 0) setCurrentText(e.target.value);
          }}
          placeholder="Enter an English prompt…"
        />

        <div className="m2-nt-controls-row">
          <label className="m2-nt-inline-control">
            <span>Top-N candidates</span>
            <input
              type="number"
              min={1}
              max={25}
              value={topK}
              onChange={(e) => setTopK(Math.min(25, Math.max(1, Number(e.target.value) || 1)))}
            />
          </label>

          <label className="m2-nt-inline-control">
            <span>Temperature</span>
            <input
              type="number"
              min={0.1}
              max={3.0}
              step={0.05}
              value={temperature}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (Number.isFinite(v) && v > 0) setTemperature(Math.min(3.0, v));
              }}
            />
          </label>

          <label className="m2-nt-inline-control m2-nt-strategy-control">
            <span>Strategy</span>
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as typeof strategy)}
            >
              <option value="temperature">Temperature sampling</option>
              <option value="greedy">Greedy (argmax)</option>
              <option value="top_k">Top-k sampling</option>
              <option value="top_p">Top-p (nucleus) sampling</option>
            </select>
          </label>
        </div>

        <div className="m2-nt-actions">
          <button
            className="m2-nt-btn primary"
            onClick={inspectDistribution}
            disabled={loading || !currentText.trim()}
          >
            <Search size={16} aria-hidden="true" />
            <span>{loading ? 'Working…' : 'Inspect probabilities'}</span>
          </button>
          <button
            className="m2-nt-btn step"
            onClick={runOneStep}
            disabled={loading || !currentText.trim()}
          >
            <Play size={16} aria-hidden="true" />
            <span>Generate 1 step</span>
          </button>
          <button className="m2-nt-btn reset" onClick={reset} disabled={loading}>
            <RotateCcw size={16} aria-hidden="true" />
            <span>Reset</span>
          </button>
          {meta && <span className="muted m2-meta-inline">{meta}</span>}
        </div>

        {error && <p className="m2-error" style={{ marginTop: 14, marginBottom: 0 }}>{error}</p>}

        <div className={`m2-nt-cand-box ${candidates.length > 0 ? 'has-results' : ''}`}>
          <div className={`m2-nt-cand-banner ${candidates.length > 0 ? 'has-results' : ''}`}>
            <CheckCircle2 size={18} aria-hidden="true" />
            <span>
              Next-token candidates (Top {candidates.length > 0 ? candidates.length : topK})
            </span>
          </div>

          {candidates.length === 0 ? (
            <div className="m2-nt-empty">
              Click <strong>Inspect probabilities</strong> or <strong>Generate 1 step</strong> to
              load real predictions from <code>{modelName}</code>.
            </div>
          ) : (
            <div className="table-wrap">
              <table className="m2-nt-table">
                <thead>
                  <tr>
                    <th className="m2-col-rank">#</th>
                    <th className="m2-col-tok">Token (next)</th>
                    <th className="m2-col-prob">Probability</th>
                    <th className="m2-col-bar">Probability (bar)</th>
                    <th className="m2-col-pct" aria-label="Percentage" />
                  </tr>
                </thead>
                <tbody>
                  {candidates.map((c, idx) => (
                    <tr key={`${c.token_id}-${idx}`}>
                      <td className="m2-col-rank">{idx + 1}</td>
                      <td className="m2-col-tok" title={`Token ID ${c.token_id} · logit ${c.logit}`}>
                        {c.token || '·'}
                      </td>
                      <td className="m2-col-prob">{c.probability.toFixed(2)}</td>
                      <td className="m2-col-bar">
                        <div className="m2-nt-bar-track">
                          <div
                            className="m2-nt-bar-fill"
                            style={{ width: `${Math.max(2, (c.probability / maxProb) * 100)}%` }}
                          />
                        </div>
                      </td>
                      <td className="m2-col-pct">{(c.probability * 100).toFixed(0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="m2-nt-gen-box">
          <div className="m2-nt-gen-title">
            <FileText size={17} aria-hidden="true" />
            <span>Generated text</span>
          </div>
          <div className="m2-nt-gen-content" aria-live="polite">
            <span>{prompt}</span>
            {steps.map((s, idx) => (
              <span
                className="m2-new-tok"
                key={idx}
                title={`Step ${idx + 1} · p=${(s.prob * 100).toFixed(1)}%`}
              >
                {s.token}
              </span>
            ))}
          </div>
          {steps.length > 0 && (
            <div className="m2-step-list">
              {steps.map((s, i) => (
                <span className="m2-step-chip" key={i}>
                  <strong>#{i + 1}</strong> &ldquo;{s.display}&rdquo; ({(s.prob * 100).toFixed(1)}%)
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
