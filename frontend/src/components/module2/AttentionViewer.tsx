import { useEffect, useState } from 'react';
import { request } from '../../services/api';

type Matrix = (number | null)[][];

type HeadData = {
  head_index: number;
  d_k: number;
  query: Matrix;
  key: Matrix;
  value: Matrix;
  dot_products: Matrix;
  scaled_scores: Matrix;
  attention_weights: Matrix;
  output: Matrix;
};

type AttentionResponse = {
  mode: string;
  disclaimer: string;
  tokens: string[];
  d_model: number;
  num_heads: number;
  d_k: number;
  causal_mask: boolean;
  heads: HeadData[];
  multi_head_output: Matrix;
};

function heatColor(value: number | null, maxAbs: number): string {
  if (value === null) return '#1a1622';
  const alpha = Math.min(0.85, Math.max(0.08, Math.abs(value) / (maxAbs || 1)));
  return value >= 0 ? `rgba(110, 134, 240, ${alpha})` : `rgba(240, 113, 120, ${alpha})`;
}

export default function AttentionViewer() {
  const [text, setText] = useState('The curious student reads clear notes');
  const [numHeads, setNumHeads] = useState(2);
  const [causalMask, setCausalMask] = useState(false);
  const [selectedHead, setSelectedHead] = useState(0);
  const [stage, setStage] = useState<'weights' | 'scaled' | 'dot' | 'qkv'>('weights');
  const [data, setData] = useState<AttentionResponse | null>(null);
  const [error, setError] = useState('');

  async function compute() {
    setError('');
    try {
      const res = await request<AttentionResponse>('/module2/attention/demo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, num_heads: numHeads, causal_mask: causalMask, d_model: 8 }),
      });
      setData(res);
      setSelectedHead(0);
    } catch (err) {
      setError(String(err));
    }
  }

  useEffect(() => {
    compute();
  }, []);

  const head = data?.heads[Math.min(selectedHead, (data?.heads.length ?? 1) - 1)];

  function renderMatrixTable(title: string, matrix: Matrix, rowLabels: string[], colLabels: string[], useHeat = true) {
    const flat = matrix.flat().filter((v): v is number => v !== null);
    const maxAbs = Math.max(...flat.map((v) => Math.abs(v)), 0.001);
    return (
      <div className="m2-matrix-wrap">
        <h4>{title}</h4>
        <table className="m2-matrix">
          <thead>
            <tr>
              <th />
              {colLabels.map((c, idx) => (
                <th key={`${c}-${idx}`}>{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, r) => (
              <tr key={`${rowLabels[r]}-${r}`}>
                <th>{rowLabels[r]}</th>
                {row.map((val, c) => (
                  <td
                    key={c}
                    className="m2-matrix-num"
                    style={useHeat ? { backgroundColor: heatColor(val, maxAbs) } : undefined}
                  >
                    {val === null ? '−∞' : val.toFixed(2)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  return (
    <section className="panel">
      <span className="m2-demo-tag">Educational demonstration · NOT loaded model weights</span>
      <h2>Self-attention &amp; multi-head attention viewer</h2>
      <p>
        Explore how Queries (<strong>Q</strong>), Keys (<strong>K</strong>), and Values (<strong>V</strong>)
        produce dot-product scores, scaling by <code>√d_k</code>, optional causal masking, softmax
        attention weights, and multi-head outputs.
      </p>

      <div className="m2-formula">
        Attention(Q, K, V) = softmax( (Q · Kᵀ) / √d_k + mask ) · V
      </div>

      <div className="m2-controls">
        <label style={{ gridColumn: 'span 2' }}>
          Short sentence (whitespace tokens, max 12)
          <input type="text" value={text} onChange={(e) => setText(e.target.value)} />
        </label>
        <label>
          Attention heads
          <select value={numHeads} onChange={(e) => setNumHeads(Number(e.target.value))}>
            <option value={1}>1 head (d_k = 8)</option>
            <option value={2}>2 heads (d_k = 4)</option>
            <option value={4}>4 heads (d_k = 2)</option>
          </select>
        </label>
        <label style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
          <input
            type="checkbox"
            checked={causalMask}
            onChange={(e) => setCausalMask(e.target.checked)}
            style={{ width: 'auto' }}
          />
          Causal mask (decoder)
        </label>
      </div>

      <div className="m2-btn-row">
        <button onClick={compute}>Recompute attention</button>
        {data && (
          <span className="muted">
            {data.num_heads} head(s) · d_model={data.d_model} · d_k={data.d_k}
          </span>
        )}
      </div>

      {error && <p className="m2-error">{error}</p>}

      {data && head && (
        <>
          <div className="m2-notice" style={{ marginTop: 12 }}>
            {data.disclaimer}
          </div>

          <div className="m2-btn-row" style={{ marginTop: 12 }}>
            {data.heads.map((h, i) => (
              <button
                key={h.head_index}
                className={selectedHead === i ? 'm2-tab active' : 'm2-tab secondary'}
                onClick={() => setSelectedHead(i)}
              >
                Head {h.head_index}
              </button>
            ))}
            <span className="muted">|</span>
            {([
              ['weights', 'Softmax weights'],
              ['scaled', 'Scaled scores'],
              ['dot', 'Raw Q·Kᵀ'],
              ['qkv', 'Q / K / V matrices'],
            ] as const).map(([key, label]) => (
              <button
                key={key}
                className={stage === key ? 'm2-tab active' : 'm2-tab secondary'}
                onClick={() => setStage(key)}
              >
                {label}
              </button>
            ))}
          </div>

          {stage === 'weights' &&
            renderMatrixTable(
              `Head ${head.head_index} · Softmax attention weights (rows sum to 1.00)`,
              head.attention_weights,
              data.tokens,
              data.tokens,
            )}
          {stage === 'scaled' &&
            renderMatrixTable(
              `Head ${head.head_index} · Scaled scores (Q·Kᵀ / √${head.d_k})${data.causal_mask ? ' with causal mask' : ''}`,
              head.scaled_scores,
              data.tokens,
              data.tokens,
            )}
          {stage === 'dot' &&
            renderMatrixTable(
              `Head ${head.head_index} · Raw dot-product scores (Q·Kᵀ)`,
              head.dot_products,
              data.tokens,
              data.tokens,
            )}
          {stage === 'qkv' && (
            <div className="m2-card-grid">
              {renderMatrixTable(
                `Query (Q) · [${data.tokens.length}×${head.d_k}]`,
                head.query,
                data.tokens,
                Array.from({ length: head.d_k }, (_, i) => `d${i + 1}`),
              )}
              {renderMatrixTable(
                `Key (K) · [${data.tokens.length}×${head.d_k}]`,
                head.key,
                data.tokens,
                Array.from({ length: head.d_k }, (_, i) => `d${i + 1}`),
              )}
              {renderMatrixTable(
                `Value (V) · [${data.tokens.length}×${head.d_k}]`,
                head.value,
                data.tokens,
                Array.from({ length: head.d_k }, (_, i) => `d${i + 1}`),
              )}
              {renderMatrixTable(
                `Weighted Sum Output · [${data.tokens.length}×${head.d_k}]`,
                head.output,
                data.tokens,
                Array.from({ length: head.d_k }, (_, i) => `d${i + 1}`),
              )}
            </div>
          )}

          {data.num_heads > 1 &&
            renderMatrixTable(
              `Concatenated multi-head output · [${data.tokens.length}×${data.d_model}]`,
              data.multi_head_output,
              data.tokens,
              Array.from({ length: data.d_model }, (_, i) => `h${Math.floor(i / data.d_k) + 1}.${(i % data.d_k) + 1}`),
              false,
            )}
        </>
      )}
    </section>
  );
}
