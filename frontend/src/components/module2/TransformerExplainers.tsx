import { useMemo, useState } from 'react';

const BLOCK_CONCEPTS = [
  {
    title: 'Token Embeddings',
    formula: 'x₀ = E[token_id] ∈ ℝ^{d_model}',
    body: 'Each integer token ID is looked up in a learned embedding table and mapped to a dense vector. Tokens that appear in similar contexts move closer together in vector space.',
    bullets: [
      'Converts discrete IDs into continuous numbers a neural network can differentiate.',
      'Typical sizes: 768 (distilgpt2, bert-base-uncased), 512 (t5-small).',
    ],
  },
  {
    title: 'Positional Information',
    formula: 'PE(pos, 2i) = sin(pos / 10000^{2i/d}),  PE(pos, 2i+1) = cos(...)',
    body: 'Self-attention treats its input as a set unless order is injected. Positional encodings (sinusoidal, learned, or rotary/RoPE) tell the model where each token sits in the sequence.',
    bullets: [
      'GPT-2 / BERT use learned positional embeddings.',
      'Original Transformer uses fixed sine/cosine waves; modern LLMs often use RoPE or relative bias (like T5).',
    ],
  },
  {
    title: 'Transformer Block',
    formula: 'h = LN(x + Attn(x));  y = LN(h + FFN(h))',
    body: 'A Transformer stacks N identical blocks. Each block combines multi-head attention (mixing information across tokens) with a position-wise feed-forward network (transforming each token independently).',
    bullets: [
      'Pre-LN (used in GPT-2) normalises before attention/FFN for steadier gradients.',
      'Post-LN (used in original BERT) normalises after the residual addition.',
    ],
  },
  {
    title: 'Feed-Forward Network (FFN)',
    formula: 'FFN(x) = W₂ · activation(W₁ · x + b₁) + b₂',
    body: 'After attention gathers context, the FFN applies a two-layer MLP to every token position separately—expanding the hidden dimension (commonly 4×) and projecting back down.',
    bullets: [
      'Adds nonlinear capacity where much factual/pattern knowledge is stored.',
      'Common activations: GELU (GPT-2, BERT), ReLU/GeGLU (T5 variants).',
    ],
  },
  {
    title: 'Residual Connections',
    formula: 'output = x + Sublayer(x)',
    body: 'Adding the block input directly back to its output creates a gradient highway during backpropagation. Without residuals, deep Transformer stacks become very hard to optimise.',
    bullets: [
      'Each layer only needs to learn a refinement (residual) rather than rewriting the whole vector.',
      'Helps preserve early token and positional signals across dozens of layers.',
    ],
  },
  {
    title: 'Layer Normalisation',
    formula: 'LN(x) = γ · (x − μ) / √(σ² + ε) + β',
    body: 'LayerNorm rescales the features within a single token vector to have mean 0 and variance 1, then applies learned scale (γ) and shift (β). Unlike BatchNorm, it does not depend on batch size.',
    bullets: [
      'Stabilises activations across both training and single-prompt inference.',
      'Variants such as RMSNorm omit the mean-centering step for efficiency.',
    ],
  },
];

export default function TransformerExplainers() {
  const [pos, setPos] = useState(3);
  const [rawVec, setRawVec] = useState('2.5, -1.0, 4.0, 0.5, -2.0, 1.5');

  const peValues = useMemo(() => {
    const d = 8;
    return Array.from({ length: d }, (_, idx) => {
      const i = Math.floor(idx / 2);
      const denom = Math.pow(10000, (2 * i) / d);
      return idx % 2 === 0 ? Math.sin(pos / denom) : Math.cos(pos / denom);
    });
  }, [pos]);

  const layerNorm = useMemo(() => {
    const nums = rawVec
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n));
    if (nums.length === 0) return null;
    const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
    const variance = nums.reduce((a, b) => a + (b - mean) ** 2, 0) / nums.length;
    const std = Math.sqrt(variance + 1e-5);
    const normed = nums.map((x) => (x - mean) / std);
    return { nums, mean, variance, std, normed };
  }, [rawVec]);

  return (
    <section className="panel">
      <span className="m2-demo-tag">Educational explainer &amp; live math</span>
      <h2>Transformer building blocks</h2>
      <p>
        Core components that turn raw token IDs into contextual representations inside modern
        language models.
      </p>

      <div className="m2-card-grid">
        {BLOCK_CONCEPTS.map((item) => (
          <article className="m2-subcard" key={item.title}>
            <h3>{item.title}</h3>
            <div className="m2-formula">{item.formula}</div>
            <p>{item.body}</p>
            <ul>
              {item.bullets.map((b) => (
                <li key={b}>{b}</li>
              ))}
            </ul>
          </article>
        ))}
      </div>

      <div className="m2-card-grid" style={{ marginTop: 18 }}>
        <article className="m2-subcard">
          <h3>Interactive sinusoidal positional encoding</h3>
          <p>
            Slide the token position to see how sine/cosine waves create a unique signature vector
            for each position (d_model = 8).
          </p>
          <div className="m2-controls">
            <label>
              Token position (pos = {pos})
              <input
                type="range"
                min={0}
                max={20}
                value={pos}
                onChange={(e) => setPos(Number(e.target.value))}
              />
            </label>
          </div>
          <div className="m2-bars">
            {peValues.map((v, idx) => (
              <div className="m2-bar-row" key={idx}>
                <span className="m2-tok">
                  dim {idx} ({idx % 2 === 0 ? 'sin' : 'cos'})
                </span>
                <div className="m2-bar-track">
                  <div
                    className={v >= 0 ? 'm2-bar-fill' : 'm2-bar-fill alt'}
                    style={{ width: `${Math.abs(v) * 100}%` }}
                  />
                </div>
                <span className="m2-bar-val">{v.toFixed(3)}</span>
              </div>
            ))}
          </div>
        </article>

        <article className="m2-subcard">
          <h3>Interactive LayerNorm calculator</h3>
          <p>
            Enter comma-separated numbers representing one token&apos;s hidden vector to see
            zero-mean, unit-variance normalisation (with γ=1, β=0).
          </p>
          <label>
            Input vector x
            <input type="text" value={rawVec} onChange={(e) => setRawVec(e.target.value)} />
          </label>
          {layerNorm && (
            <>
              <div className="m2-formula">
                μ = {layerNorm.mean.toFixed(3)} · σ² = {layerNorm.variance.toFixed(3)} · σ ={' '}
                {layerNorm.std.toFixed(3)}
              </div>
              <div className="m2-step-list">
                {layerNorm.normed.map((v, idx) => (
                  <span className="m2-step-chip" key={idx}>
                    <strong>x̂[{idx}]</strong> = {v.toFixed(3)}
                  </span>
                ))}
              </div>
            </>
          )}
        </article>
      </div>
    </section>
  );
}
