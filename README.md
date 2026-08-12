# PKCERT Task 26 – Transformers & the Attention Mechanism (Conceptual)

**Intern:** Mahin — BSCS, Islamabad Institute of Technology (Reg. No. 230201012, Batch CS 04B)

## Contents

- `Task26_Transformers_Attention_executed.ipynb` — the executed notebook (all cells run,
  outputs/plots retained). This is the deliverable.
- `Task26_Transformers_Attention.ipynb` — the same notebook, unexecuted source.
- `encoder_decoder_diagram.png` — Part B encoder/decoder block diagram (also embedded inline).
- `attention_heatmap_layer0_head0.png` — Part C extracted attention-weight heatmap (also
  embedded inline).
- `spam.csv` — SMS Spam Collection dataset (same dataset as Task 25's LSTM mini-project),
  sourced from a public GitHub mirror, used for Part C's applied classification task.

## What's covered

- **Part A (20 marks):** RNN/LSTM bottlenecks that motivated attention (referencing Task 25);
  Bahdanau/Luong encoder–decoder attention; full derivation of scaled dot-product attention,
  including a variance argument for why the `1/√d_k` scaling term is necessary; a worked
  hand-computed numerical example on a toy 3-token sequence.
- **Part B (25 marks):** multi-head attention; sinusoidal positional encoding derivation and
  its relative-position property, contrasted with learned positional embeddings; a diagram and
  full explanation of the encoder and decoder blocks (causal masking, cross-attention, residual
  connections, LayerNorm — tied back to the Task 25 vanishing-gradient discussion); self-attention
  vs. recurrent computational-complexity analysis, with sliding-window attention cited as a
  documented mitigation for the quadratic cost.
- **Part C (35 marks):** RoBERTa-base (12-layer, pretrained, 124M params) used as-is via an
  established library — see the note below on how the pretrained weights were obtained in this
  sandbox. Real attention weights are extracted from a live encoder layer via a forward hook and
  visualized. A frozen-encoder + logistic-regression classification head is trained on the SMS
  Spam Collection dataset (2,000-message stratified subsample, same dataset as Task 25) and
  evaluated (accuracy/precision/recall/F1/confusion matrix), directly against a BiLSTM retrained
  in this same notebook on the identical split for a fair, reproducible comparison.
- **Part D (20 marks):** full conceptual pipeline summary, the quantitative comparison table,
  two documented conceptual/engineering challenges and how each was resolved, and a reflection on
  Transformer limitations with sliding-window attention as the cited mitigation.

## Note on Part C's pretrained-model access

This sandboxed environment's network allowlist does not include `huggingface.co`, so
`transformers.AutoModel.from_pretrained("distilbert-base-uncased")` (the most obvious choice)
cannot reach the Hugging Face Hub. The **same class of pretrained checkpoint** (RoBERTa-base) is
legitimately obtained instead through spaCy's `en_core_web_trf` package — distributed as a
GitHub Release asset and loaded via `curated-transformers`/`spacy-transformers`, both
established open-source libraries. No attention mechanism or Transformer block is implemented
from scratch anywhere in this task; only the pretrained model's own already-implemented
attention module is inspected (via a forward hook) for the visualization step, and only a small
linear classification head is trained. This workaround, and why it still satisfies the task's
"pretrained model via an established library" requirement, is documented in full in Part C.1
and Part D.3 of the notebook.

## Key result (Part C.4)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| RoBERTa-base (frozen) + LogReg head | 0.985 | 0.929 | 0.963 | 0.946 |
| BiLSTM (Task 25 architecture, retrained on the identical split) | 0.958 | 0.825 | 0.870 | 0.847 |

## Reproducing

```bash
pip install spacy spacy-transformers curated-transformers torch scikit-learn pandas matplotlib
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.7.3/en_core_web_trf-3.7.3-py3-none-any.whl
jupyter nbconvert --to notebook --execute Task26_Transformers_Attention.ipynb
```
