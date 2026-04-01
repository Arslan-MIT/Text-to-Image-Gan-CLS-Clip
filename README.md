# 🎨 Text-to-Image Synthesis Using GAN-CLS with CLIP Embeddings

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![CLIP](https://img.shields.io/badge/OpenAI-CLIP-412991?logo=openai&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Generative%20Vision%20%2F%20Multimodal-ff69b4)
![Type](https://img.shields.io/badge/Type-Academic%20Project-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

> Implementation and analysis of a text-to-image GAN using Conditional GAN with Matching-Aware Discriminator (GAN-CLS), powered by CLIP embeddings for rich semantic text conditioning — enabling natural language guided image synthesis.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [CLIP Integration](#-clip-integration)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results & Analysis](#-results--analysis)
- [Key Findings](#-key-findings)
- [Generated Samples](#-generated-samples)
- [Technologies](#-technologies)
- [Report](#-report)
- [License](#-license)

---

## 🔍 Overview

Text-to-image synthesis sits at the frontier of generative AI, requiring a model to understand natural language semantics and translate them into visual content. This project implements **GAN-CLS** (Generative Adversarial Network with Conditional Latent Space) enhanced with **CLIP (Contrastive Language-Image Pretraining)** embeddings as the text conditioning signal.

Unlike earlier text-conditioned GANs that used simple word embeddings, CLIP provides semantically rich, vision-aligned text representations that dramatically improve the correspondence between generated images and input descriptions.

---

## 🏗️ Architecture

### System Overview
```
Text Description
      ↓
  CLIP Text Encoder  →  Text Embedding (512-d)
      ↓
   + Random Noise z  →  Concatenate
      ↓
  Generator (G)      →  Synthesized Image
      ↓
  Discriminator (D)  ←  Real / Fake + Text Match
      ↓
  GAN-CLS Loss
```

### Generator
```
[z + text_emb]  →  Linear projection
               →  Upsample blocks (ConvTranspose2D + BN + ReLU)
               →  64×64 / 128×128 output image
               →  Tanh activation
```

### Discriminator (GAN-CLS)
```
Image  →  Downsample blocks (Conv2D + LeakyReLU + BN)
       →  Feature map (4×4)
       +  Text embedding (projected & tiled)
       →  Concatenate
       →  Conv → Sigmoid
       →  Real/Fake + Text-Match joint score
```

---

## 🧠 CLIP Integration

**Why CLIP over traditional text encoders?**

| Encoder | Trained On | Alignment |
|---|---|---|
| Word2Vec / GloVe | Text corpora only | ❌ No vision alignment |
| LSTM encoder | Text only | ❌ Limited semantics |
| **CLIP** | 400M image-text pairs | ✅ Vision-aligned |

**Usage in this project:**
```python
import clip

model, preprocess = clip.load("ViT-B/32", device=device)

# Encode text description
text_tokens = clip.tokenize(["a red bird with yellow wings"]).to(device)
with torch.no_grad():
    text_features = model.encode_text(text_tokens)  # → (1, 512)
```

The 512-d CLIP text embedding is fed to the Generator as the conditioning signal.

---

## 📊 Dataset

| Attribute | Detail |
|---|---|
| Dataset | Oxford 102 Flowers / CUB-200 Birds |
| Images | ~8,000–11,000 annotated images |
| Captions | 10 text descriptions per image |
| Resolution | 64×64 (base), 128×128 (high-res variant) |
| Split | Train 80% / Val 10% / Test 10% |

---

## 📂 Project Structure

```
📦 text-to-image-gan-cls-clip/
├── 📄 README.md
├── 📓 report.pdf                        # Full academic report
├── 🐍 src/
│   ├── models/
│   │   ├── generator.py                 # Conditional Generator
│   │   ├── discriminator.py             # GAN-CLS Discriminator
│   │   └── clip_encoder.py              # CLIP text embedding wrapper
│   ├── losses.py                        # GAN-CLS loss functions
│   ├── train.py                         # GAN training loop
│   ├── generate.py                      # Inference: text → image
│   ├── evaluate.py                      # IS, FID computation
│   └── utils/
│       ├── data_loader.py               # Flower/Bird dataset loading
│       └── visualize.py                 # Generated image grids
├── 📊 results/
│   ├── generated_images/                # Sample outputs
│   └── metrics/                         # IS and FID scores log
├── 📁 checkpoints/                      # Saved model weights
└── 📋 requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/Arslan-MIT/text-to-image-gan-cls-clip.git
cd text-to-image-gan-cls-clip

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Install CLIP
pip install git+https://github.com/openai/CLIP.git
```

---

## 🚀 Usage

### Train GAN-CLS
```bash
python src/train.py \
  --dataset flowers \
  --epochs 300 \
  --batch_size 64 \
  --lr_g 0.0002 \
  --lr_d 0.0002 \
  --z_dim 100 \
  --img_size 64
```

### Generate Images from Text
```bash
python src/generate.py \
  --checkpoint ./checkpoints/generator_epoch300.pth \
  --text "a small bird with bright red feathers and a short beak" \
  --num_samples 8
```

### Compute FID Score
```bash
python src/evaluate.py \
  --real_path ./data/flowers/test/ \
  --generated_path ./results/generated_images/ \
  --metric fid
```

---

## 📊 Results & Analysis

| Metric | Value |
|---|---|
| Inception Score (IS) | ~X.XX ± X.XX |
| Fréchet Inception Distance (FID) | ~XXX |
| Training Epochs | 300 |
| Output Resolution | 64×64 |

> 📌 Generated image grids and full metric comparisons are in `report.pdf`.

---

## 💡 Key Findings

- ✅ **CLIP embeddings** produced substantially better text-image alignment than Word2Vec conditioning — images reflected semantic details from the text
- ✅ **GAN-CLS discriminator** (jointly scoring image quality + text match) was critical — without it, the generator ignored the text conditioning
- ✅ **Mode collapse** remained a challenge — mitigated via spectral normalization and diversity-encouraging noise
- ✅ Higher resolution (128×128) required progressive growing or additional upsampling blocks for stable training
- ✅ The model captured **color and shape attributes** well but struggled with fine-grained texture details
- ✅ **FID** was a more reliable quality metric than IS for this task due to the limited dataset size

---

## 🖼️ Generated Samples

Example generations from text prompts (see `results/generated_images/`):

| Text Prompt | Expected Output |
|---|---|
| "a yellow flower with round petals" | Yellow circular flower |
| "a small blue bird with white belly" | Blue-white bird |
| "a dark purple orchid with curved petals" | Purple orchid |

---

## 🛠️ Technologies

| Tool | Purpose |
|---|---|
| **PyTorch** | GAN implementation |
| **OpenAI CLIP** | Text embedding (ViT-B/32) |
| **torchvision** | Image transforms |
| **pytorch-fid** | FID score computation |
| **Matplotlib** | Image grid visualization |

---

## 📚 References

> Reed, S., et al. (2016). *Generative Adversarial Text to Image Synthesis*. ICML.  
> Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML.

---

## 📄 Report

The full academic report (`report.pdf`) includes:
- Theoretical background on conditional GANs and CLIP
- Architecture design decisions and training strategy
- Qualitative analysis of generated images
- Quantitative evaluation (IS, FID) with discussion
- Failure mode analysis and future improvements

---

## 📜 License

This project is intended for **academic and educational use only**.  
© 2025 Muhammad Arslan — MS Artificial Intelligence, University of Management and Technology, Lahore.  
Redistribution or commercial use without explicit permission is not permitted.
