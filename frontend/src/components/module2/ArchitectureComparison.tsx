import { useEffect, useState } from 'react';
import { request } from '../../services/api';

type Architecture = {
  family: 'bert' | 'gpt' | 't5';
  name: string;
  type: string;
  local_model: string;
  attention: string;
  pretraining_objective: string;
  best_for: string[];
  demo_hint: string;
  default_prompt: string;
};

type DemoResult = {
  family: string;
  model: string;
  language_scope: string;
  input: string;
  output: string;
  full_text?: string;
  predictions?: { token: string; token_id: number; probability: number }[];
};

export default function ArchitectureComparison() {
  const [items, setItems] = useState<Architecture[]>([]);
  const [family, setFamily] = useState<'bert' | 'gpt' | 't5'>('bert');
  const [text, setText] = useState('Transformers use [MASK] to relate words in a sentence.');
  const [result, setResult] = useState<DemoResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    request<{ architectures: Architecture[] }>('/module2/architectures')
      .then((res) => setItems(res.architectures))
      .catch((err) => setError(String(err)));
  }, []);

  function selectFamily(next: 'bert' | 'gpt' | 't5') {
    setFamily(next);
    setResult(null);
    setError('');
    const found = items.find((i) => i.family === next);
    if (found) setText(found.default_prompt);
  }

  async function runDemo() {
    setLoading(true);
    setError('');
    try {
      const res = await request<DemoResult>('/module2/architectures/demo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ family, text, max_new_tokens: 18 }),
      });
      setResult(res);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  const active = items.find((i) => i.family === family);

  return (
    <section className="panel">
      <h2>Encoder-only BERT vs Decoder-only GPT vs Encoder–decoder T5</h2>
      <p>
        All three families share the Transformer block, but differ in how attention masks flow
        and what objective they were pre-trained to solve. Local demos use English-focused CPU models.
      </p>

      <div className="table-wrap" style={{ marginTop: 12 }}>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Family</th>
              <th>Local CPU checkpoint</th>
              <th>Attention pattern</th>
              <th>Pre-training objective</th>
              <th>Best suited for</th>
            </tr>
          </thead>
          <tbody>
            {items.map((a) => (
              <tr key={a.family}>
                <td><strong>{a.name}</strong></td>
                <td>{a.type}</td>
                <td><code>{a.local_model}</code></td>
                <td>{a.attention}</td>
                <td>{a.pretraining_objective}</td>
                <td>{a.best_for.join(' · ')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="m2-subcard" style={{ marginTop: 18 }}>
        <h3>Try a local CPU demo</h3>
        <div className="m2-btn-row" style={{ marginBottom: 10 }}>
          {(['bert', 'gpt', 't5'] as const).map((key) => (
            <button
              key={key}
              className={family === key ? 'm2-tab active' : 'm2-tab secondary'}
              onClick={() => selectFamily(key)}
            >
              {key.toUpperCase()} ({items.find((i) => i.family === key)?.type ?? ''})
            </button>
          ))}
        </div>

        {active && <p className="muted">{active.demo_hint}</p>}

        <textarea value={text} onChange={(e) => setText(e.target.value)} />
        <div className="m2-btn-row">
          <button onClick={runDemo} disabled={loading || !text.trim()}>
            Run {family.toUpperCase()} demo
          </button>
        </div>

        {error && <p className="m2-error">{error}</p>}

        {result && (
          <div style={{ marginTop: 12 }}>
            <p className="muted">
              Model: <code>{result.model}</code> · {result.language_scope}
            </p>
            <div className="m2-generated">
              {result.full_text ? (
                <>
                  <span className="muted">{result.input}</span>
                  <span className="m2-new-tok">{result.output}</span>
                </>
              ) : (
                result.output
              )}
            </div>
            {result.predictions && result.predictions.length > 0 && (
              <div className="m2-step-list">
                {result.predictions.map((p) => (
                  <span className="m2-step-chip" key={p.token_id}>
                    <strong>{p.token}</strong> ({(p.probability * 100).toFixed(1)}%)
                  </span>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
