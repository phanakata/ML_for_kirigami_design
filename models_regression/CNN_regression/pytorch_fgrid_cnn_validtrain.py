"""
PyTorch CNN for regression
Converted from TensorFlow version: tf_fgrid_dnn_validtrain.py
"""

import sys
sys.path.append("../../tools/")

# Module to handle mapping strings <-> arrays
from helper_functions import *
# Module to read and preprocess raw data
from preprocess import *
from generate_lattice import *

# Standard modules
import numpy as np
import matplotlib.pyplot as plt

# PyTorch imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# sklearn metrics
from sklearn.metrics import r2_score


class CNNRegressor(nn.Module):
    """
    VGGNet-style CNN for regression.

    Architecture:
        Conv2D(16, 3x3) -> ReLU -> MaxPool(2x2)
        Conv2D(32, 3x3) -> ReLU -> MaxPool(2x2)
        Conv2D(64, 3x3) -> ReLU -> MaxPool(2x2)
        Flatten -> Dense(n_hidden) -> ReLU -> Dense(1)
    """

    def __init__(self, n_hidden=128, input_shape=(6, 16)):
        super(CNNRegressor, self).__init__()

        self.input_shape = input_shape

        # Convolutional layers (all with padding=1 to preserve spatial dims)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        # Pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Activation (must be defined before _calculate_flatten_size)
        self.relu = nn.ReLU()

        # Calculate the flattened size after convolutions
        # Input: (30, 80) -> conv1+pool: (15, 40) -> conv2+pool: (6, 19) -> conv3+pool: (2, 8)
        # Note: conv2 and conv3 have no padding, so dimensions reduce
        self._calculate_flatten_size()

        # Fully connected layers
        self.fc1 = nn.Linear(self.flatten_size, n_hidden)
        self.fc_out = nn.Linear(n_hidden, 1)

        # Initialize weights similar to TensorFlow
        self._init_weights()

    def _calculate_flatten_size(self):
        """Calculate the size after all conv layers by doing a forward pass with dummy data."""
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.input_shape[0], self.input_shape[1])
            x = self.pool(self.relu(self.conv1(dummy)))
            x = self.pool(self.relu(self.conv2(x)))
            # Only apply third pooling if spatial dims are large enough
            x = self.relu(self.conv3(x))
            if x.shape[2] >= 2 and x.shape[3] >= 2:
                x = self.pool(x)
                self.use_pool3 = True
            else:
                self.use_pool3 = False
            self.flatten_size = x.view(1, -1).size(1)

    def _init_weights(self):
        """Initialize weights similar to TensorFlow defaults."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.1)
                nn.init.normal_(m.bias, mean=0, std=0.1)

    def forward(self, x):
        # Reshape input: (batch, features) -> (batch, 1, 30, 80)
        x = x.view(-1, 1, self.input_shape[0], self.input_shape[1])

        # Conv block 1
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        # Conv block 2
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        # Conv block 3
        x = self.conv3(x)
        x = self.relu(x)
        if self.use_pool3:
            x = self.pool(x)

        # Flatten
        x = x.view(x.size(0), -1)

        # Fully connected
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc_out(x)

        return x


def prepare_data(downsample_factor=5):
    """Load and prepare the fine grid data.

    Parameters
    ----------
    downsample_factor : int
        Factor to downsample the grid by in each dimension.
        Original grid is 30x80, with factor=5 it becomes 6x16.
    """
    # Load the 15grid data
    alldata_15G = np.loadtxt('../../mddata/15grid_shuffled.dat')

    # Parameters to make finer grids
    NCcell_x = 3
    NCcell_y = 5
    ncell_x = 34
    ncell_y = 80

    # Original fine grid dimensions
    orig_rows = 30
    orig_cols = 80

    # Create fine grids
    listFG = []
    for i in range(len(alldata_15G)):
        cutConfigurations = alldata_15G[i, 0:-3]
        inner = generateInnerCell(NCcell_x, NCcell_y, ncell_x, ncell_y)
        inner_wCuts = makeCutsonCell(cutConfigurations, inner, NCcell_x, NCcell_y, ncell_x, ncell_y)

        # Downsample the grid to reduce memory usage
        if downsample_factor > 1:
            grid_2d = inner_wCuts.reshape(orig_rows, orig_cols)
            # Use max pooling style downsampling (preserves cuts)
            new_rows = orig_rows // downsample_factor
            new_cols = orig_cols // downsample_factor
            grid_downsampled = grid_2d.reshape(new_rows, downsample_factor,
                                                new_cols, downsample_factor).max(axis=(1, 3))
            listFG.append(grid_downsampled.flatten())
        else:
            listFG.append(inner_wCuts)

    alldata_FG = np.array(listFG)
    alldata_FG = np.append(alldata_FG, alldata_15G[:, -3:], 1)
    # The last three columns are yield strain, toughness, and yield stress

    alldata = alldata_FG

    nfeatures = len(alldata[0]) - 3
    print("Number of data:", len(alldata))
    print("Number of features (or inputs/grids):", nfeatures)

    # DON'T shuffle. Data is already pre-shuffled
    x, y = create_matrix(alldata, False, 0, 0.375, nfeatures)
    X_train, X_valid, X_test, y_train, y_valid, y_test = split_data(x, y, 0.8, 0.1)
    print("Validation size:", len(y_valid), "Test size:", len(y_test))

    # Reshape y to (N, 1)
    y_train = np.reshape(y_train, (len(y_train), 1))
    y_valid = np.reshape(y_valid, (len(y_valid), 1))
    y_test = np.reshape(y_test, (len(y_test), 1))

    return X_train, X_valid, X_test, y_train, y_valid, y_test


def train_cnn_regressor(X_train, X_valid, X_test, y_train, y_valid, y_test,
                        n_hidden=128, learning_rate=0.0001, batch_size=200,
                        epochs=300, device='cpu', input_shape=(6, 16)):
    """
    Train a CNN regressor with the given hyperparameters.

    Parameters
    ----------
    X_train, X_valid, X_test : numpy arrays
        Feature matrices
    y_train, y_valid, y_test : numpy arrays
        Target values
    n_hidden : int
        Number of hidden units in FC layer
    learning_rate : float
        Learning rate for Adam optimizer
    batch_size : int
        Batch size for training
    epochs : int
        Number of training epochs
    device : str
        Device to train on ('cpu' or 'cuda')

    Returns
    -------
    tuple : (n_hidden, r2_test, rmse_test, r2_valid, rmse_valid, r2_train, rmse_train)
    """

    # Convert to PyTorch tensors
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_valid_t = torch.FloatTensor(X_valid).to(device)
    y_valid_t = torch.FloatTensor(y_valid).to(device)
    X_test_t = torch.FloatTensor(X_test).to(device)
    y_test_t = torch.FloatTensor(y_test).to(device)

    # Create DataLoader for training
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = CNNRegressor(n_hidden=n_hidden, input_shape=input_shape).to(device)

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    total_batch = len(train_loader)
    print(f"num batch: {total_batch}")

    # Training loop
    for epoch in range(epochs):
        model.train()
        avg_cost = 0.0

        for batch_x, batch_y in train_loader:
            # Forward pass
            y_pred = model(batch_x)
            loss = criterion(y_pred, batch_y)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            avg_cost += loss.item() / total_batch

    # Evaluation
    model.eval()
    with torch.no_grad():
        # Training set
        pred_train = model(X_train_t).cpu().numpy()
        mse_train = criterion(model(X_train_t), y_train_t).item()
        r2_train = r2_score(y_train, pred_train)
        rmse_train = np.sqrt(mse_train)

        # Validation set
        pred_valid = model(X_valid_t).cpu().numpy()
        mse_valid = criterion(model(X_valid_t), y_valid_t).item()
        r2_valid = r2_score(y_valid, pred_valid)
        rmse_valid = np.sqrt(mse_valid)

        # Test set
        pred_test = model(X_test_t).cpu().numpy()
        mse_test = criterion(model(X_test_t), y_test_t).item()
        r2_test = r2_score(y_test, pred_test)
        rmse_test = np.sqrt(mse_test)

    print(f"hl, r2, rmse: {n_hidden}, {r2_test:.6f}, {rmse_test:.6f}")

    return n_hidden, r2_test, rmse_test, r2_valid, rmse_valid, r2_train, rmse_train


def main():
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Downsample factor for grid (5 reduces 30x80 to 6x16)
    downsample_factor = 5
    input_shape = (30 // downsample_factor, 80 // downsample_factor)  # (6, 16)
    print(f"Using grid size: {input_shape[0]}x{input_shape[1]}")

    # Prepare data
    X_train, X_valid, X_test, y_train, y_valid, y_test = prepare_data(downsample_factor)

    # List of different architectures to test
    # list_hls = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    list_hls = [4, 8]

    listRMSE = []
    listRMSE_v = []
    listRMSE_t = []

    for n_hidden in list_hls:
        print(f"\n--- Training with n_hidden={n_hidden} ---")
        nhidden, r2, rmse, r2_v, rmse_v, r2_t, rmse_t = train_cnn_regressor(
            X_train, X_valid, X_test, y_train, y_valid, y_test,
            n_hidden=n_hidden, learning_rate=0.0001, batch_size=8,
            epochs=30, device=device, input_shape=input_shape
        )
        listRMSE.append([nhidden, r2, rmse])
        listRMSE_v.append([nhidden, r2_v, rmse_v])
        listRMSE_t.append([nhidden, r2_t, rmse_t])

    # Save results
    np.savetxt('test_CNN_pytorch_2400G_lr0.0001e300_f16k3m_f32k3m_f64k3m.dat', np.array(listRMSE))
    np.savetxt('valid_CNN_pytorch_2400G_lr0.0001e300_f16k3m_f32k3m_f64k3m.dat', np.array(listRMSE_v))
    np.savetxt('train_CNN_pytorch_2400G_lr0.0001e300_f16k3m_f32k3m_f64k3m.dat', np.array(listRMSE_t))

    print("\nDONE")


if __name__ == "__main__":
    main()
