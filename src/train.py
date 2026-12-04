import os
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import DS1_RECORDS, DS2_RECORDS, ECGDataset
from model import ECG1DCNN


def train_model():
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  print(f'Using device: {device}')

  # 1. Load Training Dataset (DS1 Records)
  print('Loading DS1 Training Dataset...')
  train_dataset = ECGDataset(DS1_RECORDS)
  train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
  print(f'Training batches loaded: {len(train_loader)}')

  # 2. Initialize Model, Loss, and Optimizer
  model = ECG1DCNN(num_classes=4).to(device)

  # Compute class weights to handle heavy class imbalance (Normal dominates)
  labels = train_dataset.labels
  class_counts = np.bincount(labels, minlength=4)
  total_samples = len(labels)
  class_weights = total_samples / (
      4.0 * np.maximum(class_counts, 1)
  )  # Inverse frequency
  weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)

  criterion = nn.CrossEntropyLoss(weight=weights_tensor)
  optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

  # 3. Training Loop (Fast 10 epochs for assignment scope)
  num_epochs = 10
  print('\nStarting Training Loop...')

  for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_x, batch_y in train_loader:
      batch_x, batch_y = batch_x.to(device), batch_y.to(device)

      optimizer.zero_grad()
      outputs = model(batch_x)
      loss = criterion(outputs, batch_y)
      loss.backward()
      optimizer.step()

      running_loss += loss.item() * batch_x.size(0)
      _, predicted = torch.max(outputs.data, 1)
      total += batch_y.size(0)
      correct += (predicted == batch_y).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    print(
        f'Epoch [{epoch+1}/{num_epochs}] | Loss: {epoch_loss:.4f} | Acc:'
        f' {epoch_acc:.2f}%'
    )

  # 4. Save Model Artifact
  os.makedirs('models/artifacts', exist_ok=True)
  model_path = 'models/artifacts/ecg_cnn_v1.0.0.pt'
  torch.save(model.state_dict(), model_path)
  print(f'\nModel successfully saved to {model_path}')


if __name__ == '__main__':
  train_model()