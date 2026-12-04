import torch
import torch.nn as nn


class ECG1DCNN(nn.Module):

  def __init__(self, num_classes=4):
    super(ECG1DCNN, self).__init__()

    # Block 1: Input [Batch, 1, 300] -> [Batch, 32, 150]
    self.conv_block1 = nn.Sequential(
        nn.Conv1d(
            in_channels=1,
            out_channels=32,
            kernel_size=5,
            stride=1,
            padding=2,
        ),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2, stride=2),
        nn.Dropout(0.2),
    )

    # Block 2: [Batch, 32, 150] -> [Batch, 64, 75]
    self.conv_block2 = nn.Sequential(
        nn.Conv1d(
            in_channels=32,
            out_channels=64,
            kernel_size=5,
            stride=1,
            padding=2,
        ),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2, stride=2),
        nn.Dropout(0.2),
    )

    # Block 3: [Batch, 64, 75] -> [Batch, 128, 37]
    self.conv_block3 = nn.Sequential(
        nn.Conv1d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            stride=1,
            padding=1,
        ),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2, stride=2),
        nn.Dropout(0.3),
    )

    # Global Average Pooling to handle variable lengths if needed
    self.global_pool = nn.AdaptiveAvgPool1d(1)

    # Fully Connected Classifier Head for AAMI Classes (N, S, V, F -> 4 classes)
    self.classifier = nn.Sequential(
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(64, num_classes),
    )

  def forward(self, x):
    x = self.conv_block1(x)
    x = self.conv_block2(x)
    x = self.conv_block3(x)
    x = self.global_pool(x)
    x = x.view(x.size(0), -1)  # Flatten to [Batch, 128]
    out = self.classifier(x)
    return out