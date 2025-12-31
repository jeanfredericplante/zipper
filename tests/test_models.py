import unittest
import torch
import numpy as np
from zipper.models import ZipNet, ReZipNet

class TestModels(unittest.TestCase):
    def test_zipnet_forward(self):
        batch_size = 4
        window_size = 128
        feature_size = 12 # 6 features + 6 fft features

        # Create dummy input: (Batch, Channels, WindowSize)
        # ZipNet expects features first then fft
        # It slices input: x_feat = x[:, 0:6, :], x_fft = x[:, 6:12, :]

        # If create_training_with_fft returns (Batch, 2*Features, WindowSize)

        x = torch.randn(batch_size, feature_size, window_size)
        model = ZipNet(ks=5, ws=window_size, feature_size=feature_size)

        # Check forward pass
        output = model(x)
        self.assertEqual(output.shape, (batch_size,))
        self.assertTrue(torch.all(output >= 0))
        self.assertTrue(torch.all(output <= 1))

    def test_rezipnet_forward(self):
        batch_size = 4
        window_size = 128
        feature_size = 6
        # create_training_with_fft:
        # if flatten=True: X shape (N, feature_size * window_size)
        # ReZipNet input: x
        # forward:
        # lstm_out, _ = self.lstm(x.view(len(x), 1, -1))
        # This reshapes to (Batch, 1, TotalFeatures)
        # LSTM input size is fs.
        # So fs must match TotalFeatures

        input_dim = feature_size * window_size # or 2*feature_size*window_size if fft included

        x = torch.randn(batch_size, input_dim)

        model = ReZipNet(num_layers=2, hidden_dim=10, fs=input_dim, dropout=0.2)

        output = model(x)
        self.assertEqual(output.shape, (batch_size,))
        self.assertTrue(torch.all(output >= 0))
        self.assertTrue(torch.all(output <= 1))

if __name__ == '__main__':
    unittest.main()
