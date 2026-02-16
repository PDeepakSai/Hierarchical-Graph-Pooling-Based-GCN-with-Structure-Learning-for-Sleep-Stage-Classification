# Hierarchical Graph Pooling-Based GCN with Structure Learning for Sleep Stage Classification

## 📌 Overview

This project implements a graph-based deep learning approach for automatic sleep stage classification using EEG signals from the Sleep-EDF dataset.

Each 30-second EEG segment is modeled as a graph:
- Nodes represent EEG channels
- Node features are derived using Power Spectral Density (PSD)
- Edges capture inter-channel relationships

The model uses a Hierarchical Graph Pooling-based Graph Convolutional Network (HGP-SL) with dynamic structure learning to adaptively refine graph connectivity during training.

The system achieves ~83% classification accuracy.

---

## 🧠 Key Concepts

- Graph Neural Networks (GNN)
- Hierarchical Graph Pooling
- Structure Learning
- EEG Signal Processing
- Power Spectral Density (PSD)
- Sleep Stage Classification

---

## 🏗 Architecture

1. EEG signals are segmented into 30-second windows.
2. PSD features are extracted from each channel.
3. Each segment is converted into a graph structure.
4. The HGP-SL model performs:
   - Graph Convolution
   - Structure Learning
   - Hierarchical Pooling
5. Final classification is done using fully connected layers.

---

## 📊 Dataset

- Sleep-EDF Dataset
- EEG recordings with labeled sleep stages
- Each graph corresponds to one 30-second epoch

---

## 🛠 Technologies Used

- Python
- PyTorch
- PyTorch Geometric
- NumPy
- Scikit-learn
- MNE (for EEG processing)

---

