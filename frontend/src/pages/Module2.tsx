import { useEffect, useRef, useState } from 'react';
import ArchitectureComparison from '../components/module2/ArchitectureComparison';
import AttentionViewer from '../components/module2/AttentionViewer';
import DecodingPlayground from '../components/module2/DecodingPlayground';
import NextTokenViewer from '../components/module2/NextTokenViewer';
import TrainingConcepts from '../components/module2/TrainingConcepts';
import TransformerExplainers from '../components/module2/TransformerExplainers';
import { request } from '../services/api';

export type ModelInfo = {
  id: string;
  family: string;
  task: string;
  language_scope: string;
  device: string;
  cached: boolean;
  cache_status?: string;
  dependencies_ok?: boolean;
  missing_dependencies?: string[];
  ready?: boolean;
  status?: string;
  detail?: string;
  error?: string | null;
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

function normalizeModel(
  key: string,
  info: ModelInfo,
  payload: Module2Status,
  gptVerifiedReady: boolean | null,
  gptLastError: string | null,
): ModelInfo {
  const required = key === 't5' ? ['torch', 'transformers', 'sentencepiece'] : ['torch', 'transformers'];
  const missingDeps =
    info.missing_dependencies ?? required.filter((pkg) => !payload.dependencies?.[pkg]);
  const depsOk = info.dependencies_ok ?? missingDeps.length === 0;

  let ready: boolean;
  let status: string;
  let detail: string | undefined = info.detail;
  let error: string | null = info.error ?? null;

  if (key === 'gpt' && gptVerifiedReady === false && gptLastError) {
    ready = false;
    status = 'load_failed';
    detail = gptLastError;
    error = gptLastError;
  } else if (key === 'gpt' && gptVerifiedReady === true && !info.error && depsOk) {
    // A real inference request succeeded; do not let an older status schema revert it to NOT READY.
    ready = true;
    status = 'ready';
    detail = info.detail ?? 'Model verified ready by live inference response.';
    error = null;
  } else if (typeof info.ready === 'boolean' && info.status) {
    ready = info.ready;
    status = info.status;
  } else {
    // Backward-compatible derivation when a running backend omits per-model `ready`/`status`.
    if (!depsOk) {
      ready = false;
      status = 'missing_deps';
      detail = `Missing Python package(s): ${missingDeps.join(', ')}.`;
    } else if (error) {
      ready = false;
      status = 'load_failed';
      detail = error;
    } else if (payload.ready_for_inference && info.cached) {
      ready = true;
      status = 'ready';
      detail = 'Cached locally with required dependencies installed.';
    } else {
      ready = false;
      status = 'not_cached';
      detail = 'Not cached locally yet; will download on first inference if network is available.';
    }
  }

  return {
    ...info,
    cached: key === 'gpt' && gptVerifiedReady === true ? true : info.cached,
    dependencies_ok: depsOk,
    missing_dependencies: missingDeps,
    ready,
    status,
    detail,
    error,
  };
}

function normalizeStatus(
  payload: Module2Status,
  gptVerifiedReady: boolean | null,
  gptLastError: string | null,
): Module2Status {
  const models: Record<string, ModelInfo> = {};
  for (const [key, info] of Object.entries(payload.models ?? {})) {
    models[key] = normalizeModel(key, info, payload, gptVerifiedReady, gptLastError);
  }
  return {
    ...payload,
    ready_for_inference: Object.values(models).some((m) => Boolean(m.ready)),
    models,
  };
}

function statusLabel(info: ModelInfo): string {
  switch (info.status) {
    case 'ready':
      return 'READY';
    case 'load_failed':
      return 'NOT READY · LOAD FAILED';
    case 'incomplete':
      return 'NOT READY · INCOMPLETE';
    case 'missing_deps':
      return 'NOT READY · MISSING DEPS';
    case 'not_cached':
      return 'NOT READY · NOT CACHED';
    default:
      return info.ready ? 'READY' : 'NOT READY';
  }
}

function statusClass(info: ModelInfo): string {
  if (info.status === 'ready' || info.ready) return 'pill done';
  if (info.status === 'load_failed' || info.status === 'incomplete' || info.status === 'missing_deps') {
    return 'pill failed';
  }
  return 'pill';
}

export default function Module2() {
  const [section, setSection] = useState<SectionKey>('next-token');
  const [status, setStatus] = useState<Module2Status | null>(null);
  const [statusError, setStatusError] = useState('');
  const [refreshing, setRefreshing] = useState(false);
  const statusSeqRef = useRef(0);
  const gptVerifiedRef = useRef<boolean | null>(null);
  const gptLastErrorRef = useRef<string | null>(null);

  async function loadStatus() {
    const seq = ++statusSeqRef.current;
    setRefreshing(true);
    try {
      const raw = await request<Module2Status>('/module2/status');
      if (seq !== statusSeqRef.current) return;
      setStatus(normalizeStatus(raw, gptVerifiedRef.current, gptLastErrorRef.current));
      setStatusError('');
    } catch (err) {
      if (seq !== statusSeqRef.current) return;
      setStatusError(String(err));
    } finally {
      if (seq === statusSeqRef.current) setRefreshing(false);
    }
  }

  function handleGptSuccess(modelId: string) {
    statusSeqRef.current += 1;
    gptVerifiedRef.current = true;
    gptLastErrorRef.current = null;
    setStatusError('');
    setStatus((prev) => {
      if (!prev) return prev;
      const existing = prev.models.gpt;
      const updated = {
        ...prev,
        models: {
          ...prev.models,
          gpt: {
            ...existing,
            id: modelId || existing?.id || 'distilgpt2',
            cached: true,
            cache_status: 'cached',
            dependencies_ok: true,
            missing_dependencies: [],
            ready: true,
            status: 'ready',
            detail: 'Model verified ready by live inference response.',
            error: null,
          },
        },
      };
      return {
        ...updated,
        ready_for_inference: Object.values(updated.models).some((m) => Boolean(m.ready)),
      };
    });
    loadStatus();
  }

  function handleGptFailure(errorMessage: string) {
    statusSeqRef.current += 1;
    gptVerifiedRef.current = false;
    gptLastErrorRef.current = errorMessage;
    setStatus((prev) => {
      if (!prev) return prev;
      const existing = prev.models.gpt;
      const updated = {
        ...prev,
        models: {
          ...prev.models,
          gpt: {
            ...existing,
            ready: false,
            status: 'load_failed',
            detail: errorMessage,
            error: errorMessage,
          },
        },
      };
      return {
        ...updated,
        ready_for_inference: Object.values(updated.models).some((m) => Boolean(m.ready)),
      };
    });
    loadStatus();
  }

  useEffect(() => {
    loadStatus();
  }, []);

  const gptStatus = status?.models?.gpt ?? null;

  return (
    <section className="m2-root">
      <div className="m2-top-bar">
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
        <button className="secondary m2-refresh-btn" onClick={loadStatus} disabled={refreshing}>
          {refreshing ? 'Checking…' : 'Refresh status'}
        </button>
      </div>

      <div className="m2-notice" role="note">
        <strong>English-focused models:</strong> Local CPU demo models (<code>distilgpt2</code>,{' '}
        <code>bert-base-uncased</code>, and <code>t5-small</code>) are{' '}
        <strong>English-focused</strong>. Results on non-English or code-mixed text may be weak or
        unreliable. Attention demonstrations use transparent educational calculations and do not
        claim to expose internal weights of a loaded model.
      </div>

      {statusError && (
        <p className="m2-error">
          Could not reach Module 2 status endpoint: {statusError}. Make sure the FastAPI backend is
          running.
        </p>
      )}

      {section === 'next-token' && (
        <NextTokenViewer
          gptStatus={gptStatus}
          statusError={statusError}
          onRefreshStatus={loadStatus}
          onGptSuccess={handleGptSuccess}
          onGptFailure={handleGptFailure}
        />
      )}
      {section === 'decoding' && <DecodingPlayground />}
      {section === 'attention' && <AttentionViewer />}
      {section === 'transformer' && <TransformerExplainers />}
      {section === 'architectures' && <ArchitectureComparison />}
      {section === 'training' && <TrainingConcepts />}

      {status && (
        <div className="panel m2-status-card">
          <div className="m2-model-head" style={{ marginBottom: 12 }}>
            <div>
              <h3 style={{ margin: 0 }}>Local CPU model runtime</h3>
              <p className="muted" style={{ margin: '4px 0 0', fontSize: '0.82rem' }}>
                Live status from <code>/api/module2/status</code> · Cache: <code>{status.cache_dir}</code>
              </p>
            </div>
            <span className={status.ready_for_inference ? 'pill done' : 'pill failed'}>
              {status.ready_for_inference ? 'READY' : 'NOT READY'}
            </span>
          </div>
          <div className="m2-model-grid">
            {Object.entries(status.models).map(([key, info]) => (
              <div className="m2-model-card" key={key}>
                <div className="m2-model-head">
                  <strong>{info.id}</strong>
                  <span className={statusClass(info)}>{statusLabel(info)}</span>
                </div>
                <small>
                  {info.family} · {info.device.toUpperCase()} · {info.language_scope}
                </small>
                <p>{info.task}</p>
                {info.detail && (
                  <p
                    className={
                      info.status === 'load_failed' ||
                      info.status === 'incomplete' ||
                      info.status === 'missing_deps'
                        ? 'm2-error'
                        : 'muted'
                    }
                    style={{ marginTop: 8, fontSize: '0.78rem' }}
                  >
                    {info.detail}
                  </p>
                )}
              </div>
            ))}
          </div>
          <div className="m2-dep-row">
            {Object.entries(status.dependencies).map(([pkg, ok]) => (
              <span key={pkg} className={`m2-dep ${ok ? 'ok' : 'missing'}`}>
                {ok ? '✓' : '✕'} {pkg}
              </span>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
