<div align="center">

# ✨ TinyStories GPT-2 (124M) — Trained From Scratch

**A complete LLM training pipeline:** from HuggingFace data loading to PyTorch training, instruction fine-tuning, and deployment on Hugging Face Hub.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Google Colab](https://img.shields.io/badge/Google_Colab-Pro-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)

### 🚀 [Live Demo — Try the model on Hugging Face](https://huggingface.co/Abdourakib/tinystories-gpt2-124m)

*GPT-2–style transformer trained on **1 million** children’s stories from TinyStories — built to learn the full stack: tokenization, training loops, scheduling, checkpoints, and deployment.*

---

</div>

## 🎯 Quick Start

1. **Try the model** — Open the **[Hugging Face model card](https://huggingface.co/Abdourakib/tinystories-gpt2-124m)** and run generation in the browser.
2. **Load in Python** — Use `transformers` + `torch` (see [Load & generate](#-load--generate-with-hugging-face)).
3. **Train yourself** — Follow [Installation](#-installation), then mirror the [pipeline steps](#-complete-pipeline) (Colab + Drive recommended for checkpoints).

---

## 📑 Table of Contents

- [Quick Start](#-quick-start)
- [Project Overview](#-project-overview)
- [Model Architecture](#-model-architecture)
- [Architecture Diagram](#-architecture-diagram-ascii)
- [Dataset](#-dataset)
- [Training Details](#-training-details)
- [Phase Comparison](#-phase-comparison-pre-training-vs-instruction-tuning)
- [Training Loss Curve](#-training-loss-curve)
- [Results](#-results)
- [Example Output](#-example-output)
- [Load & Generate](#-load--generate-with-hugging-face)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Complete Pipeline](#-complete-pipeline)
- [Technologies](#-technologies)
- [What I Learned](#-what-i-learned)
- [Contributing](#-contributing)
- [License](#-license)

---

## 📖 Project Overview

This project trains a **GPT-2** language model **from scratch** using **PyTorch** and **Hugging Face Transformers** on **1 million** children’s stories from the TinyStories ecosystem. The objective was to internalize the **end-to-end LLM workflow**: data ingestion, tokenization, model configuration, training loop mechanics, validation, checkpointing, generation, optional instruction tuning, and **Hugging Face Hub** deployment.

| | |
|---:|---|
| **Base architecture** | GPT-2 (decoder-only Transformer) |
| **Parameters** | 124M |
| **Demo** | [huggingface.co/Abdourakib/tinystories-gpt2-124m](https://huggingface.co/Abdourakib/tinystories-gpt2-124m) |

---

## 🧠 Model Architecture

| Hyperparameter | Value |
|----------------|-------|
| **Base** | GPT-2 Transformer |
| **Parameters** | 124,000,000 |
| **Vocabulary size** | 50,257 tokens |
| **Context window (block size)** | 512 tokens |
| **Embedding size (`n_embd`)** | 768 |
| **Attention heads (`n_head`)** | 12 |
| **Transformer layers (`n_layer`)** | 12 |
| **Dropout** | 0.1 |
| **Tokenizer** | `GPT2TokenizerFast` |

---

## 🏗️ Architecture Diagram (ASCII)

```
                         ┌─────────────────────────────────────┐
                         │         INPUT TOKEN IDS              │
                         │    shape: [batch, seq_len ≤ 512]     │
                         └─────────────────┬───────────────────┘
                                           │
                         ┌─────────────────▼───────────────────┐
                         │   Token + Position Embeddings        │
                         │   (vocab 50257 → n_embd 768)         │
                         └─────────────────┬───────────────────┘
                                           │
              ┌────────────────────────────┼────────────────────────────┐
              │                 GPT-2 BLOCK × 12                      │
              │  ┌──────────────────────────────────────────────────┐  │
              │  │  LayerNorm → Multi-Head Self-Attention (12 heads) │  │
              │  │              ↓ residual + dropout                  │  │
              │  │  LayerNorm → MLP (768 → 4×768 → 768)              │  │
              │  │              ↓ residual + dropout                  │  │
              │  └──────────────────────────────────────────────────┘  │
              │                         ... repeat ...                   │
              └────────────────────────────┬───────────────────────────┘
                                           │
                         ┌─────────────────▼───────────────────┐
                         │   Final LayerNorm                      │
                         └─────────────────┬───────────────────┘
                                           │
                         ┌─────────────────▼───────────────────┐
                         │   LM Head: 768 → 50257 logits       │
                         └─────────────────┬───────────────────┘
                                           │
                         ┌─────────────────▼───────────────────┐
                         │   Next-token prediction / loss       │
                         └─────────────────────────────────────┘
```

---

## 📚 Dataset

| Item | Detail |
|------|--------|
| **HF dataset** | `karpathy/tinystories-gpt4-clean` |
| **Total stories in corpus** | ~2.7M |
| **Stories used for training** | 1,000,000 |
| **Train** | 900,000 |
| **Validation** | 70,000 |
| **Test** | 30,000 |
| **Avg. story length** | ~400 tokens |

Splits follow a **90% / 7% / 3%** train / validation / test ratio.

---

## ⚙️ Training Details

| Setting | Value |
|---------|--------|
| **Framework** | PyTorch + Hugging Face Transformers |
| **Hardware** | NVIDIA RTX PRO 6000 Blackwell (G4), 96GB VRAM |
| **Platform** | Google Colab Pro |
| **Total steps** | 100,000 |
| **Batch size** | 16 |
| **Learning rate** | 3e-4 (cosine schedule) |
| **Warmup steps** | 10,000 |
| **Best validation loss** | **1.1295** |
| **Optimizer** | AdamW (weight decay 0.01) |
| **Gradient clipping** | 1.0 |

---

## 🔀 Phase Comparison: Pre-training vs Instruction Tuning

| Aspect | Phase 1 — TinyStories pre-training | Phase 2 — Alpaca instruction tuning |
|--------|-------------------------------------|--------------------------------------|
| **Goal** | Next-token prediction on stories | Follow instructions / QA-style behavior |
| **Dataset** | `karpathy/tinystories-gpt4-clean` (1M stories) | `tatsu-lab/alpaca` (46,801 examples) |
| **Steps** | 100,000 | 100,000 |
| **Learning rate** | 3e-4 (+ cosine, warmup) | 1e-5 |
| **Focus** | Language modeling, narrative coherence | Instruction following, reduced catastrophic forgetting considerations |

---

## 📉 Training Loss Curve

> *No plot image is bundled in this README; below is a concise textual description of the expected behavior.*

- **Warmup (0–10k steps):** Loss decreases steadily as the learning rate ramps up — stabilizing optimization early and avoiding large gradient spikes.
- **Mid-training:** Validation loss trends downward with cosine decay; short plateaus are normal as the model fits diverse story patterns.
- **Late training:** Improvements slow; **best validation loss 1.1295** was tracked to select checkpoints.
- **Validation cadence:** Evaluated **every 500 steps** to monitor generalization without excessive overhead.

For a publication-style figure, export your trainer logs (e.g. TensorBoard / CSV) and replace this section with a PNG/SVG.

---

## 📊 Results

| Metric | Value |
|--------|-------|
| **Best validation loss (Phase 1)** | 1.1295 |
| **Model size** | 124M parameters |
| **Context length** | 512 tokens |
| **Tokenizer** | GPT-2 BPE (50,257 vocab) |

---

## 📝 Example Output

The model can generate coherent **children’s story** continuations, for example:

> Once upon a time there was a little cat called Mimi. She loved to play with her toys, but one day she got very sad because she couldn't find her favorite toy. Mimi asked her mom why she had to clean it up, and she said I don't know. Her mom replied Don't worry sweetheart, I'll help you look for your toy. They searched everywhere and finally found the toy under Mimi's bed! Mimi was so happy and hugged her mom tight. Then they both played together on the clean floor. From that day forward, Mimi never forgot how much fun she had playing with her friends. They all lived happily ever after!

---

## 💻 Load & Generate with Hugging Face

**Install dependencies** (see [Installation](#-installation)), then:

```python
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import torch

model_id = "Abdourakib/tinystories-gpt2-124m"

tokenizer = GPT2TokenizerFast.from_pretrained(model_id)
model = GPT2LMHeadModel.from_pretrained(model_id)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

prompt = "Once upon a time, a small rabbit found a magic key."
inputs = tokenizer(prompt, return_tensors="pt").to(device)

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )

print(tokenizer.decode(out[0], skip_special_tokens=True))
```

**Load config only** (useful for matching training setup):

```python
from transformers import GPT2Config

config = GPT2Config(
    vocab_size=50257,
    n_positions=512,
    n_embd=768,
    n_layer=12,
    n_head=12,
    resid_pdrop=0.1,
    embd_pdrop=0.1,
    attn_pdrop=0.1,
)
```

---

## 📁 Project Structure

```
gpt-from-scratch/
├── README.md                 # This file
├── LICENSE                   # MIT
├── requirements.txt          # Python dependencies
├── notebooks/
│   └── train_tinystories_gpt2.ipynb   # Colab: data → train → generate
├── scripts/
│   ├── tokenize_dataset.py   # Tokenization + splits
│   ├── train.py              # Training loop, checkpoints
│   └── push_to_hub.py        # Upload to Hugging Face Hub
├── configs/
│   └── gpt2_124m.yaml        # Hyperparameters (optional)
└── checkpoints/              # Saved weights (gitignored)
    └── best/
```

> Adjust folder names to match your actual repository layout.

---

## 📦 Installation

```bash
# Python 3.12 recommended
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "transformers>=4.40" "datasets>=2.18" accelerate tqdm numpy
```

**Optional (Hub upload):**

```bash
pip install huggingface_hub
huggingface-cli login
```

---

## 🔄 Complete Pipeline

1. ✅ Environment setup and GPU verification  
2. ✅ Google Drive mounting (Colab) for checkpoint persistence  
3. ✅ Dataset loading from Hugging Face (`karpathy/tinystories-gpt4-clean`)  
4. ✅ Load & save `GPT2TokenizerFast`  
5. ✅ Tokenization with padding / truncation to block size **512**  
6. ✅ Train / validation / test split (**90 / 7 / 3**)  
7. ✅ `DataLoader` + `DataCollatorForLanguageModeling`  
8. ✅ `GPT2Config` + `GPT2LMHeadModel` from scratch  
9. ✅ Training loop: forward → loss → backward → **grad clip 1.0** → AdamW → scheduler → validation **every 500 steps** → checkpoint **every 1000 steps** + best-model save  
10. ✅ Story generation with sampling (`top_k`, `top_p`, temperature)  
11. ✅ Instruction fine-tuning on **Alpaca** (`tatsu-lab/alpaca`)  
12. ✅ Deploy to **Hugging Face Hub** — [Abdourakib/tinystories-gpt2-124m](https://huggingface.co/Abdourakib/tinystories-gpt2-124m)

---

## 🛠️ Technologies

| Tech | Role |
|------|------|
| Python 3.12 | Language |
| PyTorch 2.10 | Tensors, autograd, training |
| Hugging Face Transformers | GPT-2, tokenizer, trainer utilities |
| Hugging Face Datasets | Streaming / map / split |
| Google Colab Pro | GPU runtime |
| tqdm | Progress bars |
| NumPy | Numerical helpers |

---

## 🎓 What I Learned

- **Transformer internals** — how attention, residuals, and layer stacks compose a decoder-only LM.  
- **Vocabulary vs context** — vocab size (50,257) is *token identity*; block size (512) is *sequence length* — different roles.  
- **Hyperparameters** — `n_embd`, `n_head`, `n_layer`, dropout: what each controls in capacity vs regularization.  
- **Tokenization** — BPE, special tokens, padding/truncation for fixed-length batches.  
- **DataLoader & collators** — batching variable text into LM labels with masking.  
- **Training loop** — loss, backward, **gradient clipping**, optimizer and **cosine + warmup** scheduling.  
- **Checkpointing** — save/resume, best-model tracking by validation loss.  
- **Catastrophic forgetting** — awareness when adding instruction tuning on top of pre-training.  
- **Instruction fine-tuning** — Alpaca-style data and smaller LR for behavior alignment.  
- **Deployment** — pushing weights and tokenizer to Hugging Face for sharing and demos.

---

## 🤝 Contributing

Contributions are welcome.

1. Fork the repository  
2. Create a branch (`git checkout -b feature/your-idea`)  
3. Commit focused changes with clear messages  
4. Open a Pull Request describing motivation and testing

Please keep PRs scoped (docs, bugs, or small improvements) unless discussed in an issue first.

---

## 📄 License

This project is released under the **MIT License** — see the [`LICENSE`](LICENSE) file in the repository.

---

<div align="center">

**⭐ If this README helped you, consider starring the repo on [GitHub](https://github.com/Abdrakib/gpt-from-scratch)! ⭐**

*Built with curiosity, PyTorch, and a lot of TinyStories.*

</div>
