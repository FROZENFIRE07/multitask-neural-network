# 🧠 Multitask Neural Network (PyTorch)

This is an experimental project where I explore **multitask learning** using a simple fully connected neural network in PyTorch. The network takes just **2 numerical inputs** and performs **3 classification tasks** simultaneously.

## 🧪 Purpose

This project is part of my ongoing **deep learning practice and experimentation**. My goal is to deepen understanding of:
- Multitask architectures
- Loss function design
- Gradient flow visualization
- Training behavior across tasks

## 🔍 Tasks Learned by the Network

Given two inputs `x1` and `x2`, the network learns to:
1. **Task 1**: Classify which number is greater
2. **Task 2**: Predict whether the sum `x1 + x2 > 1`
3. **Task 3**: Check if the numbers are "square-like" (e.g., close in value)

Each task uses its own `CrossEntropyLoss`. The total loss is the sum of all three.

## ⚙️ Model Architecture

- Shared input: 2 features
- Two hidden layers (`tanh` activation)
- Three output heads (one per task)
- Optimizer: `SGD`
- Trained over 1000 epochs

## 📈 Results

- Loss converges smoothly across epochs
- All 3 tasks perform accurately on test inputs
- Computation graph visualized using `torchviz`

| Training Loss Curve | Console Output | Computation Graph |
|---------------------|----------------|-------------------|
| ![loss](losses.png) | ![console](console_output.png) | ![graph](computation_graph.png) |

## 🧠 Key Learnings

- How to combine multiple losses effectively
- Importance of shared representation in multitask learning
- Visualization of gradient flow and parameter connections

## 🛠️ Tech Used

- Python 3.11
- PyTorch
- Matplotlib
- Torchviz

## 🚀 Run It

```bash
python mother_nn1.py
