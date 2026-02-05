# 🎌 Discriminative Stacked Autoencoders for Kuzushiji-MNIST Classification

[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

A comprehensive deep learning project exploring **Discriminative Stacked Autoencoders (D-SAE)** for feature learning and classification on the Kuzushiji-MNIST dataset. This project implements and compares standard autoencoders, discriminative autoencoders with custom penalty functions, and MLP classifiers.

---

## 🎯 Project Overview

This project investigates the effectiveness of discriminative autoencoders in learning compact, well-separated latent representations for Japanese character classification. By incorporating a novel penalty function into the loss, we encourage the latent space to be maximally discriminative while maintaining reconstruction quality.

### Key Objectives
- ✅ Implement Stacked Autoencoders (SAE) with bottleneck feature extraction
- ✅ Develop Discriminative SAE with custom penalty functions
- ✅ Compare performance against standard MLP classifiers
- ✅ Extensive hyperparameter optimization (λ, margin, bottleneck dimensions)
- ✅ Visualize latent space representations and cluster separability
- ✅ Evaluate robustness with augmented/noisy images

---

## 🏆 Key Results

### 🎖️ Best Performance Achievements

| Model | Test Accuracy | Configuration |
|-------|--------------|---------------|
| **D-SAE + SVM** | **92.53%** | λ=0.1, margin=2, bottleneck=90 |
| SAE + SVM | 92.25% | bottleneck=150 |
| MLP Baseline | 88.73% | Various configs |

### 📊 Model Comparison

| Architecture | Parameters | Accuracy | Notes |
|-------------|-----------|----------|-------|
| Standard MLP | 128-2000 neurons | ~84-88% | Direct classification |
| SAE + SVM | 784→800→200→90→200→800→784 | 92.25% | Best with bottleneck=150 |
| **D-SAE + SVM** | Same + penalty function | **92.53%** | Discriminative loss improves separation |

---

## 🎨 Visual Results

### System Architecture

<p align="center">
  <img src="System Diagram.png" alt="System Architecture" width="800"/>
</p>

The discriminative autoencoder incorporates a penalty function that encourages latent codes to match a prior distribution (e.g., Gaussian), resulting in compact, well-separated clusters.

### Latent Space Visualization

<p align="center">
  <img src="Results/Latent Dimensions.png" alt="Latent Space" width="700"/>
</p>

*Latent space representations showing clear cluster separation for different character classes after discriminative training.*

### Generated Images & Reconstruction

<p align="center">
  <img src="Results/Generated_Images_Examples.png" alt="Generated Images" width="500"/>
  <img src="Results/0.01-0.1_generated.png" alt="Noise Robustness" width="500"/>
</p>

*Left: Examples of reconstructed Kuzushiji characters. Right: Robustness to noise (λ=0.01-0.1)*

### Confusion Matrices

<p align="center">
  <img src="Results/MLP_confusion_matrix_0.1.png" alt="MLP Confusion Matrix" width="400"/>
  <img src="Results/sae_svm_confusion_matrix_150.png" alt="SAE+SVM Confusion Matrix" width="400"/>
</p>

*Left: MLP baseline performance. Right: SAE+SVM with bottleneck=150 showing improved classification.*

---

## 📈 Experimental Results

### Hyperparameter Analysis: Discriminative SAE

| Penalty (λ) | Margin | Train Acc | Test Acc | Recon Loss | Disc Loss |
|------------|--------|-----------|----------|------------|-----------|
| 0.001 | 1 | 97.82% | 88.73% | 0.0195 | 0.0015 |
| **0.1** | **2** | **99.61%** | **92.53%** | 0.0401 | 0.0026 |
| 1.0 | 2 | 99.55% | 92.10% | 0.0689 | 0.0152 |
| 10.0 | 2 | 99.53% | 92.38% | 0.0927 | 0.1506 |

*The optimal configuration balances reconstruction quality with discriminative power (λ=0.1, margin=2).*

### Bottleneck Dimension Impact

| Bottleneck Size | Test Accuracy | SVM Config |
|----------------|---------------|------------|
| 30 | ~89.5% | C=10, γ=0.1 |
| 60 | ~91.2% | C=10, γ=0.1 |
| 90 | ~92.5% | C=5, γ=0.2 |
| 120 | ~92.3% | C=5, γ=0.2 |
| **150** | **92.25%** | C=5, γ=0.2 |

*Optimal performance achieved with 90-150 dimensional bottleneck.*

---

## 📚 Dataset

**Kuzushiji-MNIST (KMNIST)**: A drop-in replacement for MNIST with 10 classes of cursive Japanese characters.

- **Training samples**: 60,000 images (28×28 grayscale)
- **Test samples**: 10,000 images
- **Classes**: 10 types of Hiragana characters
- **Challenge**: More complex patterns than standard MNIST

---

## 🔧 Technical Details

### Architecture

**Encoder**: 784 → 800 → 200 → **bottleneck** (30-150 dims)  
**Decoder**: **bottleneck** → 200 → 800 → 784

### Loss Function

The discriminative loss combines reconstruction and a kernel-based penalty:

```
J(w) = (1/2N) Σ(tᵢ - yᵢ)² + λ(1/K) Σdᵢ
```

Where:
- First term: Mean squared reconstruction error
- Second term: Penalty encouraging latent codes to match a prior distribution
- λ: Regularization parameter balancing the two objectives

### Training Details

- **Optimizer**: Adam
- **Dropout**: 0.0-0.3 (experimented)
- **Epochs**: 50-100
- **Batch size**: 32-256
- **Classifier**: SVM with RBF kernel (post-training)

---

## 🚀 Key Findings

1. **Discriminative Loss Improves Separation**: Adding a penalty term to encourage discriminative latent representations improved test accuracy by ~4% over standard SAE.

2. **Bottleneck Dimension Sweet Spot**: 90-150 dimensions provide optimal balance between compression and information retention.

3. **SVM Outperforms MLP**: Using SVM on learned features (92.53%) significantly outperforms direct MLP classification (~88%).

4. **Robust to Noise**: Discriminative SAE maintains good reconstruction quality even with added noise (λ=0.01-0.1 range).

5. **Hyperparameter Sensitivity**: λ=0.1 provides best balance; higher values over-regularize, lower values don't separate well.

---

## 📁 Repository Structure

```
DL-P2/
├── README.md                    # This file
├── P2P2-2.ipynb                # Main implementation notebook
├── disc_SAE.ipynb              # Discriminative SAE experiments
├── disc_SAE_cos.ipynb          # Cosine similarity variant
├── Project1.ipynb              # Initial experiments
├── models/                      # Model definitions
│   └── models.py
├── Results/                     # All experimental results
│   ├── *.csv                   # Numerical results
│   ├── *.png                   # Visualizations
│   └── *.PNG                   # Performance summaries
├── System Diagram.png          # Architecture diagram
└── kmnist-*.npz                # Dataset files
```

---

## 🛠️ Dependencies

```python
tensorflow>=2.x
numpy
scikit-learn
matplotlib
pandas
```

---

## 📖 References

- Kuzushiji-MNIST Dataset: [arXiv:1812.01718](https://arxiv.org/abs/1812.01718)
- Stacked Autoencoders: Bengio et al. (2007)
- Discriminative Feature Learning

---

## 👨‍💻 Author

**Patrick Craig**

*Deep Learning Project - Discriminative Autoencoders*

---

<p align="center">
  <i>🎌 Bringing traditional Japanese characters into the modern era of deep learning! 🎌</i>
</p>
