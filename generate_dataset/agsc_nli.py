"""
AGSC — NLI precision gate (shared decision module)
===================================================
Single source of truth for the AGSC-NLI stage-2 decision. The CLI
(agsc_cli_v2.py) and any future batch evaluator both import from here, so the
interactive tool and the reported numbers cannot drift apart — the same
anti-drift discipline agsc_cli.py applies by importing agsc_decision from
evaluate_agsc_v4.py.

Why bidirectional:
  NLI entailment is directional. "How do I return a damaged product?" may
  weakly entail "How do I exchange a damaged product?" in one direction while
  the reverse direction is clearly neutral/contradictory. Scoring both
  directions and taking the MINIMUM entailment probability makes the gate
  symmetric and strict — which is what a cache needs, because a cache hit is a
  symmetric claim ("these two queries want the same answer").

Why min(entail) rather than argmax label:
  argmax only rejects when contradiction/neutral WINS. min(p_entail) >= t
  rejects whenever entailment is merely not confident in either direction, so
  neutral pairs (the common shape of Cat D intent flips) are killed too.

Labels:
  NLI checkpoints do NOT agree on logit column order —
  cross-encoder/nli-deberta-v3-small and cross-encoder/nli-MiniLM2-L6-H768
  differ. Column indices are therefore always resolved by NAME from
  model.config.id2label, never assumed.

Caveat carried by every caller:
  These checkpoints are trained on declarative premise/hypothesis pairs
  (SNLI/MNLI). Cache queries are frequently interrogative, which is
  out-of-distribution. See OOD_NOTE.
"""
import numpy as np

# ── Model registry ────────────────────────────────────────────────────────────
# Aliases match evaluate_nli.py's registry so both tools name models the same way.
NLI_MODELS = {
    "deberta-s": "cross-encoder/nli-deberta-v3-small",
    "minilm":    "cross-encoder/nli-MiniLM2-L6-H768",
    "deberta-b": "cross-encoder/nli-deberta-v3-base",
    "roberta":   "cross-encoder/nli-roberta-base",
}
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"

# nli_threshold has NOT been tuned on a val split. 0.5 is a placeholder.
DEFAULT_NLI_THRESHOLD = 0.5

UNTUNED_NOTE = (
    "nli_threshold is an UNTUNED default - tune it on the val split "
    "before any headline claim"
)
OOD_NOTE = (
    "NLI checkpoints are trained on declarative statement pairs; these queries "
    "are often interrogative, so NLI-on-questions is somewhat out-of-distribution "
    "- validate before relying on it"
)

# Lazily populated: {resolved_model_id: (CrossEncoder, {label_name: col_index})}
_NLI_CACHE = {}


def resolve_model_name(name=None):
    """Accept either a registry alias ('deberta-s') or a full HF model id."""
    if not name:
        return DEFAULT_NLI_MODEL
    return NLI_MODELS.get(name, name)


def _read_label_map(model):
    """
    Return {label_name_lowercase: logit_column_index}.

    CRITICAL: label order varies across NLI checkpoints, so this reads
    id2label from the model config by name. Only falls back to a guess if the
    config is unreadable, and says so loudly if it has to.
    """
    for cfg in (getattr(model, "config", None),
                getattr(getattr(model, "model", None), "config", None)):
        id2label = getattr(cfg, "id2label", None)
        if id2label:
            return {str(v).lower(): int(k) for k, v in id2label.items()}
        label2id = getattr(cfg, "label2id", None)
        if label2id:
            return {str(k).lower(): int(v) for k, v in label2id.items()}

    raise RuntimeError(
        "could not read id2label/label2id from the NLI model config - refusing "
        "to guess label column order, since it differs across checkpoints"
    )


def load_nli(model_name=None):
    """
    Load the NLI cross-encoder once per process and cache it.
    Returns (model, label_map). Import of sentence_transformers is deferred so
    that --embedder/--objective errors surface before a slow model load.
    """
    model_id = resolve_model_name(model_name)
    if model_id not in _NLI_CACHE:
        from sentence_transformers.cross_encoder import CrossEncoder
        model = CrossEncoder(model_id)
        _NLI_CACHE[model_id] = (model, _read_label_map(model))
    return _NLI_CACHE[model_id]


def _softmax(row):
    row = np.asarray(row, dtype=float)
    e = np.exp(row - row.max())
    return e / e.sum()


def nli_scores_batch(pairs, model_name=None, batch_size=32, show_progress=False):
    """
    Batched form of nli_scores: score many pairs BIDIRECTIONALLY in one pass.

    pairs: iterable of (query_a, query_b).
    Returns a list of dicts, each identical in shape to nli_scores()'s return.

    Both directions for every pair go into a SINGLE model.predict call
    (flattened as [A->B, B->A, A->B, B->A, ...]), which is what makes this
    worth having over a loop — an 800-pair sweep is 1600 forward passes.

    nli_scores() delegates here, so the per-pair and batch paths are the same
    code and cannot drift apart.
    """
    pairs = [(str(a), str(b)) for a, b in pairs]
    model, label_map = load_nli(model_name)

    missing = [l for l in ("entailment", "neutral", "contradiction") if l not in label_map]
    if missing:
        raise RuntimeError(f"NLI model is missing expected label(s) {missing}; "
                           f"config reports {sorted(label_map)}")

    i_ent = label_map["entailment"]
    i_neu = label_map["neutral"]
    i_con = label_map["contradiction"]
    idx2label = {v: k for k, v in label_map.items()}
    resolved = resolve_model_name(model_name)

    if not pairs:
        return []

    # Flatten both directions, score once, then unflatten.
    flat = []
    for a, b in pairs:
        flat.append((a, b))
        flat.append((b, a))

    logits = np.asarray(
        model.predict(flat, batch_size=batch_size, show_progress_bar=show_progress),
        dtype=float,
    ).reshape(len(flat), -1)

    out = []
    for i in range(len(pairs)):
        p_ab = _softmax(logits[2 * i])
        p_ba = _softmax(logits[2 * i + 1])
        out.append({
            "p_entail_ab":  float(p_ab[i_ent]),
            "p_neutral_ab": float(p_ab[i_neu]),
            "p_contra_ab":  float(p_ab[i_con]),
            "p_entail_ba":  float(p_ba[i_ent]),
            "p_neutral_ba": float(p_ba[i_neu]),
            "p_contra_ba":  float(p_ba[i_con]),
            "pred_label_ab": idx2label[int(np.argmax(p_ab))],
            "pred_label_ba": idx2label[int(np.argmax(p_ba))],
            "model": resolved,
            "label_map": label_map,
        })
    return out


def nli_scores(query_a, query_b, model_name=None):
    """
    Score the pair BIDIRECTIONALLY with an NLI cross-encoder and return
    per-label probabilities (softmax over the logits) for both directions.

    Full queries are passed, NOT extracted anchors: NLI is trained on complete
    sentences, and anchor fragments would be doubly out-of-distribution.

    Returns dict:
      p_entail_ab,  p_neutral_ab,  p_contra_ab    (premise=A, hypothesis=B)
      p_entail_ba,  p_neutral_ba,  p_contra_ba    (premise=B, hypothesis=A)
      pred_label_ab, pred_label_ba                (argmax label, for display)
      model, label_map

    Thin wrapper over nli_scores_batch so there is exactly one implementation.
    """
    return nli_scores_batch([(query_a, query_b)], model_name)[0]


def nli_decision(scores, nli_threshold=DEFAULT_NLI_THRESHOLD):
    """
    The stage-2 precision gate. Strict and deliberately biased toward
    rejecting:

        KEEP the hit only if min(p_entail(A->B), p_entail(B->A)) >= threshold

    Consequence (intended): contradiction OR neutral in EITHER direction kills
    the hit. That is exactly the behaviour wanted for Cat D intent flips, whose
    cosine is high enough to pass the recall gate.

    Returns (keep: bool, min_entail: float).
    """
    min_entail = min(scores["p_entail_ab"], scores["p_entail_ba"])
    return bool(min_entail >= nli_threshold), float(min_entail)
