from torch import nn


class NN(nn.Module):

    def __init__(self, n_in: int, hidden_dim: int, dropout: float, num_classes: int = 2):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.net(x)