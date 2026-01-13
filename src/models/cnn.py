from torch import nn

class Net(nn.Module):
    def __init__(self, in_channels, depth, splits, dropout):
        super(Net, self).__init__()
        self.in_channels = in_channels
        self.depth = depth
        self.splits = splits
        self.dropout = dropout
        widths = splits_to_channel(self.depth, self.splits)

        self.blocks = nn.ModuleList()
        c_in = in_channels
        for i, c_out in enumerate(widths):
            block = []
            block.append(nn.Conv2d(c_in, c_out, kernel_size=3))
            block.append(nn.BatchNorm2d(c_out))
            block.append(nn.ReLU())
            if i == 1 or i == len(widths)-1:
                block.append(nn.MaxPool2d(kernel_size=2, stride=2))

            self.blocks.append(nn.Sequential(*block))
            c_in = c_out

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c_in, 2)
        )
    
    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        x = self.classifier(x)
        return x

def splits_to_counts(depth, split):
    if depth <= 0:
        raise ValueError("depth must be positive.")

    raw = [p * depth for p in split]
    base = [int(x) for x in raw]
    remain = depth - sum(base)

    res = [(raw[i] - base[i], i) for i in range(3)]
    res.sort(reverse=True)
    for i in range(remain):
        base[res[i][1]] += 1
    return base

def splits_to_channel(depth, split):
    low  = 16
    mid  = 32
    high = 64
    n_low, n_mid, n_high = splits_to_counts(depth, split)
    return [low]*n_low + [mid]*n_mid + [high]*n_high