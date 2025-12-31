import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class ZipNet(nn.Module):
    ## input channel 128x1
    def __init__(self, ks=5, ws=128, feature_size=6):
        # ws: Window size, which is the time series input size
        # feature_size: 6 (number of channels)
        # features already ordered by by features first and fft last
        # ks: kernel_size
        # kernel_size: conv size
        # 128 -> 128 - ks + 1 = 124*6 ->

        super(ZipNet,self).__init__()
        num_conv = 3;
        num_layer_conv = 72 #36
        num_fc = 30;
        self.flat_conv_size = ws
        self.feature_size = feature_size
        for i in range(num_conv):
            self.flat_conv_size = (self.flat_conv_size - ks + 1)/2
        self.flat_conv_size = int(self.flat_conv_size)*num_layer_conv
        self.flat_fft_size = ws * (feature_size // 2)
        self.conv1 = nn.Conv1d(feature_size // 2, num_layer_conv, ks)
        self.bn1 = nn.BatchNorm1d(num_layer_conv)
        self.conv2 = nn.Conv1d(num_layer_conv, num_layer_conv, ks)
        self.bn2 = nn.BatchNorm1d(num_layer_conv)
        self.conv3 = nn.Conv1d(num_layer_conv, num_layer_conv, ks)
        self.fc1 = nn.Linear(self.flat_conv_size + self.flat_fft_size, num_fc)
        self.bn3 = nn.BatchNorm1d(num_fc)
        self.fc2 = nn.Linear(num_fc, 1)


    def forward(self, x):
        # input is batch, [feats,fft_feats], samples
        # x shape: (batch_size, channels, sequence_length) or similar depending on data loader
        # Assuming input x has shape (Batch, Channels, WindowSize)
        # However, create_training_with_fft stacks features and fft.
        # If flatten=False, shape is (Batch, 2*num_features, WindowSize) if add_fft=True

        idx_feat = np.arange(self.feature_size // 2)
        idx_fft = self.feature_size // 2 + np.arange(self.feature_size // 2)

        x_feat  = x[:,idx_feat,:]; x_fft = x[:,idx_fft,:]

        # Conv on features
        xf = self.conv1(x_feat) # 128 -> 124
        xf = F.max_pool1d(F.relu(xf), 2) # 124 -> 62
        xf = self.conv2(xf) # 62 -> 58
        xf = F.max_pool1d(F.relu(xf), 2) # 58 -> 29
        xf = self.conv3(xf) # 29 -> 25
        xf = F.max_pool1d(F.relu(xf), 2) # 25 -> 12 (approx)

        # Flatten and fully connected
        xf = xf.view(-1, self.flat_conv_size)
        xfft= x_fft.view(-1, self.flat_fft_size)

        x = torch.cat((xf, xfft), 1)
        x = F.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x).squeeze())
        return x

class ReZipNet(nn.Module):
    ## input channel wsx3
    def __init__(self, num_layers=10, hidden_dim=5, fs=128, dropout=0.2):
        # fs: feature size
        super(ReZipNet,self).__init__()
        self.lstm = nn.LSTM(fs, hidden_dim, num_layers=num_layers, dropout=dropout)
        self.hidden2prob = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)


    def forward(self,x):
        # Input shape: (Batch, 1, FeatureSize*WindowSize) ? Or (Batch, 1, Flattened)
        # Based on notebook: X_trn = X_trn.reshape(X_trn.shape[0],1,-1)
        # And: lstm_out, _ = self.lstm(x.view(len(x), 1, -1))
        # This implies sequence length is 1? Or batch size is dim 0.
        # LSTM input: (seq_len, batch, input_size) or (batch, seq_len, input_size) if batch_first=True
        # The notebook code: x.view(len(x), 1, -1) -> (Batch, 1, Features)
        # This means seq_len=Batch, batch=1 ?? No, len(x) is Batch size.
        # So it treats the whole batch as a sequence of length Batch with batch_size=1?
        # That seems wrong for standard training where samples are independent.
        # However, let's keep the logic from the notebook.
        # Notebook: lstm_out, _ = self.lstm(x.view(len(x), 1, -1))
        # If x is (Batch, Features), view -> (Batch, 1, Features).
        # LSTM expects (L, N, Hin). So L=Batch, N=1, Hin=Features.
        # This implies it processes the batch as a sequence. This is weird if samples are i.i.d.
        # But maybe it's intended?

        lstm_out, _ = self.lstm(x.view(len(x), 1, -1))
        lstm_out = self.dropout(lstm_out)
        y = self.hidden2prob(lstm_out.view(len(x), -1))
        y = torch.sigmoid(y).squeeze()
        return y
