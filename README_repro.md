# Deep Zip Reproduction

This repository contains the refactored code for the Deep Zip project, which uses machine learning to detect open zippers using magnetometer data.

## Installation

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Install the package:
   ```bash
   pip install -e .
   ```

## Structure

*   `zipper/`: Python package containing the core logic.
    *   `preprocessing.py`: Data loading, filtering, and feature extraction.
    *   `models.py`: PyTorch models (`ZipNet` and `ReZipNet`).
    *   `utils.py`: Utility functions for evaluation and visualization.
*   `tests/`: Unit tests for the models.

## Usage

### Training (if data is available)

The original data is expected to be in `../input/zipper4/zipper4`. Since this data is not included in the repository, you cannot run the full training pipeline without it.

However, you can use the provided modules to build your own training script or process your own data collected with the [LowFlyer iOS app](https://github.com/jeanfredericplante/lowflyer).

Example usage of the model:

```python
import torch
from zipper.models import ZipNet

# Create a random input tensor (Batch Size, Channels, Window Size)
# Channels = 12 (6 raw sensor data + 6 FFT)
# Window Size = 128
x = torch.randn(1, 12, 128)

# Initialize model
model = ZipNet(ks=5, ws=128, feature_size=12)

# Forward pass
output = model(x)
print(f"Prediction: {output.item()}")
```

## Running Tests

To verify that the models are working correctly (architecturally):

```bash
python3 -m unittest tests/test_models.py
```
