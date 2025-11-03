# Breast Cancer Classification using PyTorch

This project demonstrates how to build, train, and evaluate a binary classification neural network using the Breast Cancer dataset from sklearn.
The model is implemented in PyTorch with optimization techniques such as mini-batching, dropout regularization, and learning rate scheduling.

## Project Overview

The goal of this project is to classify whether a tumor is malignant or benign based on 30 diagnostic features.

This project serves as a hands-on example of:

- Neural network creation using torch.nn.Sequential
- Efficient training with mini-batches
- Dropout for regularization
- Dynamic learning rate scheduling
- Visualization of model training performance

## Workflow Summary

1. **Load and preprocess data**

   - The dataset is loaded from sklearn.datasets.load_breast_cancer.
   - Features are standardized using StandardScaler for stable training.
   - Data is split into training and testing sets with train_test_split.

2. **Create DataLoaders**

   - Training and testing data are wrapped in TensorDataset objects.
   - The DataLoader is used to feed mini-batches into the model.

3. **Define Model Architecture**

   - A simple feedforward neural network using nn.Sequential.
   - Includes two hidden layers and a Dropout layer for regularization.

4. **Compile and Train**

   - Loss: Binary Cross-Entropy (BCELoss)
   - Optimizer: Adam
   - Scheduler: ReduceLROnPlateau — reduces learning rate when validation loss plateaus.

5. **Validate and Plot Results**

   - Tracks both training loss and validation loss each epoch.
   - Results are visualized using Matplotlib.

## Model Architecture

```python
model = nn.Sequential(
   nn.Linear(30, 16),
   nn.ReLU(),
   nn.Dropout(0.3),
   nn.Linear(16, 8),
   nn.ReLU(),
   nn.Linear(8, 1),
   nn.Sigmoid()
)
```

- Input: 30 standardized numerical features
- Hidden Layers: 2 fully connected layers with ReLU activation
- Dropout: 30% dropout rate to prevent overfitting
- Output: Single neuron with Sigmoid activation for binary classification

## Optimization Details

| Technique | Purpose |
| --- | --- |
| Mini-batching | Improves efficiency and gradient stability |
| Dropout | Prevents overfitting by randomly deactivating neurons |
| Learning Rate Scheduler | Gradually reduces rate for smoother convergence |
| BCELoss | Measures binary cross-entropy loss between predictions and true labels |

## Dependencies

Install required libraries:

```bash
pip install torch scikit-learn matplotlib
```

## Running the Script

Run the training script directly:

```bash
python main.py
```
