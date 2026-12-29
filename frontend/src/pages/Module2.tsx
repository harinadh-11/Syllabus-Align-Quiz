import { useEffect, useState } from 'react';
import ArchitectureComparison from '../components/module2/ArchitectureComparison';
import AttentionViewer from '../components/module2/AttentionViewer';
import DecodingPlayground from '../components/module2/DecodingPlayground';
import NextTokenViewer from '../components/module2/NextTokenViewer';
import TrainingConcepts from '../components/module2/TrainingConcepts';
import TransformerExplainers from '../components/module2/TransformerExplainers';
import { request } from '../services/api';

type ModelInfo = {
  id: string;
  family: string;
  task: string;
  language_scope: string;
  device: string;
  cached: boolean;
};

type Module2Status = {
  module: number;
  title: string;
  device: string;
  cache_dir: string;
  local_files_only: boolean;
  max_new_tokens: number;
  language_notice: string;
  dependencies: Record<string, boolean>;
  ready_for_inference: boolean;
  models: Record<string, ModelInfo>;
};

type SectionKey =
  | 'next-token'
  | 'decoding'
  | 'attention'
  | 'transformer'
  | 'architectures'
  | 'training';

const SECTIONS: { key: SectionKey; label: string }[] = [
  { key: 'next-token', label: 'Next-token viewer' },
  { key: 'decoding', label: 'Decoding playground' },
  { key: 'attention', label: 'Attention viewer' },
  { key: 'transformer', label: 'Transformer blocks' },
  { key: 'architectures', label: 'BERT vs GPT vs T5' },
  { key: 'training', label: 'Training & limits' },
];

export default function Module2() {
  const [section, setSection] = useState<SectionKey>('next-token');
  const [status, setStatus] = useState<Module2Status | null>(null);
  const [statusError, setStatusError] = useState('');

  useEffect(() => {
    request<Module2Status>('/module2/status')
      .then((data) => {
        setStatus(data);
        setStatusError('');
      })
      .catch((err) => setStatusError(String(err)));
  }, []);

  return (
    <section className="m2-root">
      <div className="panel m2-banner">
        <div>
          <span className="eyebrow">FOUNDATIONS OF GENERATIVE MODELS · MODULE 02</span>
          <h2>Interactive Generative Model Lab</h2>
          <p>
            Explore next-token prediction, decoding strategies, attention mechanics, Transformer
            building blocks, architecture families, and training concepts.
          </p>
        </div>
        <div className="m2-badge-stack">
          <span className="pill m2-lang-pill">English-focused models</span>
          <span className="pill">CPU mode</span>
        </div>
      </div>

      <div className="m2-notice" role="note">
        <strong>Language &amp; model note:</strong> The local CPU models configured for Module 2
        (<code>distilgpt2</code>, <code>bert-base-uncased</code>, and <code>t5-small</code>) are{' '}
        <strong>English-focused</strong>. Results on non-English or code-mixed text may be weak or
        unreliable. Attention demonstrations use transparent educational calculations and do not
        claim to expose internal weights of a loaded model.
      </div>

      <div className="panel m2-status-card">
        <h3>Local CPU model runtime</h3>
        {statusError && (
          <p className="m2-error">
            Could not reach Module 2 status endpoint: {statusError}. Make sure the FastAPI backend
            is running.
          </p>
        )}
        {status && (
          <>
            <div className="m2-model-grid">
              {Object.entries(status.models).map(([key, info]) => (
                <div className="m2-model-card" key={key}>
                  <div className="m2-model-head">
                    <strong>{info.id}</strong>
                    <span className={`pill ${info.cached ? 'done' : ''}`}>
                      {info.cached ? 'cached' : 'not cached'}
                    </span>
                  </div>
                  <small>
                    {info.family} · {info.device.toUpperCase()} · {info.language_scope}
                  </small>
                  <p>{info.task}</p>
                </div>
              ))}
            </div>
            <div className="m2-dep-row">
              {Object.entries(status.dependencies).map(([pkg, ok]) => (
                <span key={pkg} className={`m2-dep ${ok ? 'ok' : 'missing'}`}>
                  {ok ? '✓' : '✕'} {pkg}
                </span>
              ))}
              <span className="muted">
                Cache: <code>{status.cache_dir}</code>
              </span>
            </div>
          </>
        )}
      </div>

      <nav className="m2-tabs" aria-label="Module 2 sections">
        {SECTIONS.map((item) => (
          <button
            key={item.key}
            className={section === item.key ? 'm2-tab active' : 'm2-tab secondary'}
            onClick={() => setSection(item.key)}
          >
            {item.label}
          </button>
        ))}
      </nav>

      {section === 'next-token' && <NextTokenViewer />}
      {section === 'decoding' && <DecodingPlayground />}
      {section === 'attention' && <AttentionViewer />}
      {section === 'transformer' && <TransformerExplainers />}
      {section === 'architectures' && <ArchitectureComparison />}
      {section === 'training' && <TrainingConcepts />}
    </section>
  );
}
