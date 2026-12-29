import { useState } from 'react';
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

export default function NextTokenViewer() {
  const [prompt, setPrompt] = useState('The Transformer architecture changed natural language processing because');
  const [currentText, setCurrentText] = useState(prompt);
  const [topK, setTopK] = useState(10);
  const [temperature, setTemperature] = useState(1.0);
  const [strategy, setStrategy] = useState<'greedy' | 'temperature' | 'top_k' | 'top_p'>('temperature');
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [steps, setSteps] = useState<StepRecord[]>([]);
  const [meta, setMeta] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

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
    } catch (err) {
      setError(String(err));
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
    } catch (err) {
      setError(String(err));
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
    <section className="panel">
      <h2>Next-token probability viewer &amp; autoregressive stepping</h2>
      <p>
        Inspect the highest-probability next tokens predicted by <code>distilgpt2</code> on CPU,
        then append one generated token at a time to see how autoregressive context grows.
      </p>

      <label>
        Initial prompt (English-focused)
        <textarea
          value={prompt}
          onChange={(e) => {
            setPrompt(e.target.value);
            if (steps.length === 0) setCurrentText(e.target.value);
          }}
        />
      </label>

      <div className="m2-controls">
        <label>
          Top-N candidates ({topK})
          <input
            type="range"
            min={3}
            max={20}
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
          />
        </label>
        <label>
          Temperature ({temperature.toFixed(2)})
          <input
            type="range"
            min={0.1}
            max={2.5}
            step={0.1}
            value={temperature}
            onChange={(e) => setTemperature(Number(e.target.value))}
          />
        </label>
        <label>
          Step strategy
          <select value={strategy} onChange={(e) => setStrategy(e.target.value as typeof strategy)}>
            <option value="greedy">Greedy (argmax)</option>
            <option value="temperature">Temperature sampling</option>
            <option value="top_k">Top-k sampling</option>
            <option value="top_p">Top-p (nucleus) sampling</option>
          </select>
        </label>
      </div>

      <div className="m2-btn-row">
        <button onClick={inspectDistribution} disabled={loading || !currentText.trim()}>
          Inspect probabilities
        </button>
        <button onClick={runOneStep} disabled={loading || !currentText.trim()}>
          Generate 1 step
        </button>
        <button className="secondary" onClick={reset} disabled={loading}>
          Reset
        </button>
        {meta && <span className="muted">{meta}</span>}
      </div>

      {error && <p className="m2-error">{error}</p>}

      <div className="m2-generated" aria-live="polite">
        <span>{prompt}</span>
        {steps.map((s, idx) => (
          <span className="m2-new-tok" key={idx} title={`Step ${idx + 1} · p=${(s.prob * 100).toFixed(1)}%`}>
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

      {candidates.length > 0 && (
        <div className="m2-bars">
          {candidates.map((c) => (
            <div className="m2-bar-row" key={`${c.token_id}-${c.token}`}>
              <span className="m2-tok" title={`Token ID ${c.token_id} · logit ${c.logit}`}>
                {c.token || '·'}
              </span>
              <div className="m2-bar-track">
                <div
                  className="m2-bar-fill"
                  style={{ width: `${Math.max(2, (c.probability / maxProb) * 100)}%` }}
                />
              </div>
              <span className="m2-bar-val">{(c.probability * 100).toFixed(2)}%</span>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
