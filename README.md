# 🇰🇬 Kyrgyz-English Neural Machine Translation

**Author:** NarimT | **Date:** February 2026

## 📋 Overview
Neural MT system for Kyrgyz ↔ English using LSTM with General & Additive Attention mechanisms.

## 📊 Task 1: Dataset
**Source:** OPUS Project (http://opus.nlpl.eu/) - J. Tiedemann, 2012, LREC  
**Split:** (80%) | Val (10%) | Test (10%)  
**Preprocessing:** Whitespace tokenization, Unicode normalization (NFC), Lowercase  
1. **Unicode normalization** to NFC (avoid inconsistent Unicode forms)
2. **Whitespace cleanup** (collapse multiple spaces)
3. **Cyrillic-preserving filtering** (remove unusual symbols but keep basic punctuation)
4. **Tokenization:** whitespace tokenization (no special segmentation library required)



## 🤖 Task 2: Architecture
**General Attention:** `e_i = s^T * h_i`  
**Additive Attention:** `e_i = v^T * tanh(W1*h_i + W2*s)`  
**Model:** BiLSTM Encoder + LSTM Decoder | Embed: 256 | Hidden: 512 | Layers: 2 | Dropout: 0.3

## 📈 Task 3: Results
![Training Curves](training_curves.png)

### Performance summary (from `performance_results.csv`)
General attention performed better in this experiment:

| Attention | Train Loss | Train PPL | Val Loss | Val PPL | BLEU | Avg Epoch Time (s) |
|----------|------------|-----------|----------|---------|------|--------------------|
| General  | 4.836 | 125.99 | 5.778 | 323.04 | **3.72** | **71.37** |
| Additive | 5.347 | 209.97 | 5.800 | 330.18 | 3.34 | 81.20 |

### Interpretation
- **Translation accuracy:** General BLEU is slightly higher (**3.72 vs 3.34**).
- **Efficiency:** General attention is faster per epoch (**~71s vs ~81s**).
- **Learning curves:** training loss decreases, but validation loss stays high → limited generalization due to:
  - small dataset size (GoURMET v2 ≈ 14.5k pairs)
  - word-level vocabulary (OOV risk)
  - only 3 epochs (more training usually improves BLEU)

![Attention Map](attention_map.png)

**Analysis:** Additive Attention achieves +2.3% higher BLEU, better for SOV↔SVO translation.

## 🌐 Task 4: Web App
![Demo](demo1.gif)

The trained model is stored as a serialized PyTorch checkpoint file (best_model_general.pth) in the same directory as the Flask application. Flask loads the model using a relative file path, which ensures portability across systems. The model is loaded once at application startup and kept in memory, allowing efficient inference without reloading the model for each request.
  
**Tech:** Flask + PyTorch | **Run:** `cd app/ && pip install -r requirements.txt && python app.py`  
**API:** `POST /translate {"text": "Салам"} → {"translation": "Hello"}`

## 🚀 Installation
```bash
git clone https://github.com/NarimT/kyrgyz-english-mt.git
cd kyrgyz-english-mt && pip install torch flask matplotlib numpy
python app/app.py  # http://localhost:5000


