"""Small GRU that watches the target's past positions and predicts where it
will be HORIZONS steps from now. It runs one step at a time (GRUCell) so it can
sit inside the env wrapper, like an online world model of the hand."""
import torch
import torch.nn as nn

HORIZONS = (5, 10)  # 0.1 s and 0.2 s ahead
POS_SCALE = 10.0     # positions are ~0.2 m; scale to ~1 for the network


class TargetGRU(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.hidden = hidden
        # input: current position and change since last step
        self.cell = nn.GRUCell(4, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(),
                                  nn.Linear(64, 2 * len(HORIZONS)))

    def init_hidden(self, batch):
        return torch.zeros(batch, self.hidden)

    def step(self, pos, prev_pos, h):
        """pos, prev_pos: (B, 2) in metres. Returns predicted displacement
        (future - current) for each horizon, shape (B, 2*len(HORIZONS)), metres."""
        x = torch.cat([pos * POS_SCALE, (pos - prev_pos) * POS_SCALE * 10], dim=-1)
        h = self.cell(x, h)
        return self.head(h) / POS_SCALE, h
