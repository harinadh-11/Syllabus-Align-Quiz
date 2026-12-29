const TRAINING_TOPICS = [
  {
    title: 'Scaling Laws',
    stage: 'Capacity & Compute',
    summary:
      'Empirical scaling laws (e.g. Kaplan, Chinchilla) show that language-model loss decreases predictably as model parameters (N), training tokens (D), and compute (C) grow together.',
    points: [
      'Training a smaller model on more tokens can outperform an under-trained larger model at the same compute budget.',
      'Scaling improves fluency and broad knowledge, but does not eliminate hallucinations or reasoning errors.',
    ],
  },
  {
    title: 'Pre-training',
    stage: 'Stage 1 · Self-supervised',
    summary:
      'The model learns general language statistics from massive unlabeled corpora using a self-supervised objective such as next-token prediction (GPT) or masked token prediction (BERT).',
    points: [
      'Most expensive stage in compute, memory, and energy.',
      'Produces a base model good at text completion, not yet reliably helpful at following instructions.',
    ],
  },
  {
    title: 'Fine-tuning',
    stage: 'Stage 2 · Task / Domain adaptation',
    summary:
      'Weights of a pre-trained model are further updated on a smaller, curated dataset (e.g. classification labels, question-answer pairs, or instruction examples).',
    points: [
      'Full fine-tuning updates every weight; parameter-efficient methods (LoRA, adapters) train only small add-on matrices.',
      'Note: actual fine-tuning is intentionally out of scope for Module 2.',
    ],
  },
  {
    title: 'Alignment',
    stage: 'Stage 3 · Helpful, Honest, Harmless',
    summary:
      'Alignment shapes model outputs toward human preferences and safety constraints—typically via Supervised Fine-Tuning (SFT) followed by preference optimisation such as RLHF or DPO.',
    points: [
      'SFT demonstrates desired response format and tone.',
      'RLHF trains a reward model from human comparisons and optimises with RL; DPO optimises preferences directly.',
    ],
  },
  {
    title: 'Model Limitations',
    stage: 'Responsible Use',
    summary:
      'Even strong generative models are probabilistic next-token predictors rather than verified databases or causal reasoners.',
    points: [
      'Hallucinations: fluent, confident statements that are factually wrong or fabricated.',
      'Knowledge cutoffs: static weights cannot know events after training ended.',
      'Bias & language skew: English-focused checkpoints (like distilgpt2, bert-base-uncased, t5-small) degrade sharply on low-resource or mixed-script text.',
      'Context limits & brittle reasoning: long prompts lose fidelity; arithmetic and strict logic require external verification.',
    ],
  },
];

export default function TrainingConcepts() {
  return (
    <section className="panel">
      <h2>Scaling, training lifecycle, alignment &amp; limitations</h2>
      <p>
        From raw internet text to an aligned assistant—and where generative models still fail.
      </p>

      <div className="m2-formula">
        Raw Corpus → Pre-training (Base Model) → Fine-tuning / SFT → Alignment (RLHF / DPO) → Evaluation &amp; Guardrails
      </div>

      <div className="m2-card-grid">
        {TRAINING_TOPICS.map((topic) => (
          <article className="m2-subcard" key={topic.title}>
            <span className="eyebrow">{topic.stage}</span>
            <h3 style={{ marginTop: 6 }}>{topic.title}</h3>
            <p>{topic.summary}</p>
            <ul>
              {topic.points.map((pt) => (
                <li key={pt}>{pt}</li>
              ))}
            </ul>
          </article>
        ))}
      </div>
    </section>
  );
}
