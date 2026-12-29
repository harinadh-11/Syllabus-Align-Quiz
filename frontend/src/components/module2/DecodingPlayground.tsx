import { useState } from 'react';
import { request } from '../../services/api';

type Candidate = {
  token_id: number;
  token: string;
  logit: number;
  probability: number;
};

type CompareResult = {
  label: string;
  temperature: number;
  top_k: number;
  top_p: number;
  continuation: string;
  full_text: string;
  first_step_candidates: Candidate[];
  steps: { step: number; token_id: number; token: string; probability: number }[];
};

type CompareResponse = {
  model: string;
  language_scope: string;
  seed: number;
  max_new_tokens: number;
  results: CompareResult[];
};

export default function DecodingPlayground() {
  const [prompt, setPrompt] = useState('A good college lecture about neural networks always starts with');
  const [temperature, setTemperature] = useState(0.4);
  const [topK, setTopK] = useState(8);
  const [topP, setTopP] = useState(0.85);
  const [maxNewTokens, setMaxNewTokens] = useState(12);
  const [seed, setSeed] = useState(42);
  const [results, setResults] = useState<CompareResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function runComparison() {
    setLoading(true);
    setError('');
    try {
      const res = await request<CompareResponse>('/module2/decode/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt,
          max_new_tokens: maxNewTokens,
          seed,
          configs: [
            { label: `Temperature (${temperature.toFixed(1)})`, temperature, top_k: 0, top_p: 1.0 },
            { label: `Top-k (k=${topK})`, temperature: 1.0, top_k: topK, top_p: 1.0 },
            { label: `Top-p (p=${topP.toFixed(2)})`, temperature: 1.0, top_k: 0, top_p: topP },
          ],
        }),
      });
      setResults(res.results);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="panel">
      <h2>Decoding playground: Temperature vs Top-k vs Top-p</h2>
      <p>
        Compare how three decoding filters reshape the exact same initial logits from{' '}
        <code>distilgpt2</code> using a shared random seed so differences come from the strategy.
      </p>

      <label>
        Shared prompt (English-focused)
        <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} />
      </label>

      <div className="m2-controls">
        <label>
          Temperature ({temperature.toFixed(1)})
          <input
            type="range"
            min={0.1}
            max={2.2}
            step={0.1}
            value={temperature}
            onChange={(e) => setTemperature(Number(e.target.value))}
          />
        </label>
        <label>
          Top-k ({topK})
          <input
            type="range"
            min={1}
            max={40}
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
          />
        </label>
        <label>
          Top-p ({topP.toFixed(2)})
          <input
            type="range"
            min={0.1}
            max={1.0}
            step={0.05}
            value={topP}
            onChange={(e) => setTopP(Number(e.target.value))}
          />
        </label>
        <label>
          Max new tokens ({maxNewTokens})
          <input
            type="range"
            min={4}
            max={24}
            value={maxNewTokens}
            onChange={(e) => setMaxNewTokens(Number(e.target.value))}
          />
        </label>
        <label>
          Seed
          <input type="number" min={0} value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
        </label>
      </div>

      <div className="m2-btn-row">
        <button onClick={runComparison} disabled={loading || !prompt.trim()}>
          Compare strategies
        </button>
      </div>

      {error && <p className="m2-error">{error}</p>}

      {results.length > 0 && (
        <div className="m2-compare-grid">
          {results.map((item) => {
            const maxP = Math.max(...item.first_step_candidates.map((c) => c.probability), 0.0001);
            return (
              <article className="m2-compare-card" key={item.label}>
                <h4>{item.label}</h4>
                <small className="muted">
                  T={item.temperature} · k={item.top_k || 'all'} · p={item.top_p}
                </small>
                <div className="m2-generated">
                  <span className="muted">{prompt}</span>
                  <span className="m2-new-tok">{item.continuation}</span>
                </div>
                <p className="muted" style={{ marginBottom: 6 }}>First-step filtered probabilities</p>
                <div className="m2-bars">
                  {item.first_step_candidates.map((c) => (
                    <div className="m2-bar-row" key={`${item.label}-${c.token_id}`}>
                      <span className="m2-tok">{c.token || '·'}</span>
                      <div className="m2-bar-track">
                        <div
                          className="m2-bar-fill alt"
                          style={{ width: `${Math.max(2, (c.probability / maxP) * 100)}%` }}
                        />
                      </div>
                      <span className="m2-bar-val">{(c.probability * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
