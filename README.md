# Odin — A GPT-style Language Model Built from Scratch

Odin is a decoder-only transformer language model written from first principles in PyTorch, with no `nn.Transformer` and no pretrained weights. The project covers the whole LLM lifecycle at small scale: a custom tokenizer, the model architecture, a training pipeline with knowledge distillation, evaluation, and a chat web app served over a REST API.

![Python](https://img.shields.io/badge/Python-3.10-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![Flask](https://img.shields.io/badge/API-Flask-black) ![W&B](https://img.shields.io/badge/tracking-Weights%20%26%20Biases-yellow)

## What I built

- **Transformer from scratch** (`model.py`): multi-head self-attention with causal masking, position-wise feed-forward layers, residual blocks with layer normalisation and token + positional embeddings.
- **Custom BPE tokenizer** (`advanced_tokenizer.json`) with a 32k vocabulary.
- **Training pipeline** (`train_odin.py`):
  - mixed data from SQuAD, Natural Questions and TinyStories
  - **knowledge distillation** from a larger teacher model (DialoGPT-large), using a KL-divergence loss blended with cross-entropy
  - warmup + cosine LR schedule, gradient clipping, checkpointing
  - Weights & Biases logging
- **Evaluation suite** (`evaluation_suite.py`): perplexity and generation-quality checks.
- **Inference server** (`server.py`): Flask API with temperature and top-p sampling, repetition detection and response cleaning.
- **Web chat UI** (`web-chat/`): plain HTML/CSS/JS front end for talking to the model.

## Architecture

```
tokens ─► embedding + positional encoding
             │
      ┌──────────▼──────────┐
      │ Masked MHA + Add&Norm │  × N layers
      │ FeedForward + Add&Norm│
      └──────────┬──────────┘
                 ▼
          LM head ─► next-token logits
```

## Quick start

```bash
pip install -r requirements.txt
python train_odin.py            # train (GPU recommended)
python test_model.py            # sanity-check generation
python server.py                # API + chat UI on http://localhost:5000
```

See [TRAINING_GUIDE.md](TRAINING_GUIDE.md) for configuration options and [roadmap.md](roadmap.md) for planned work.

## What I learned

Building every component by hand made the trade-offs concrete. Attention cost grows quadratically with context length, distillation needs careful temperature tuning, and a small model can produce fluent text while still lacking factual grounding. This project is a learning exercise in LLM internals, not a production chatbot.
