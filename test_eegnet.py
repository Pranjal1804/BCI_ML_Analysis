import torch
import torch.nn as nn

class EEGNet(nn.Module):
    def __init__(self, channels=8, samples=77):
        super(EEGNet, self).__init__()
        # Block 1
        self.conv1 = nn.Conv2d(1, 16, (1, 32), padding=(0, 16), bias=False)
        self.batchnorm1 = nn.BatchNorm2d(16)
        
        # Block 2
        self.depthwise1 = nn.Conv2d(16, 32, (channels, 1), groups=16, bias=False)
        self.batchnorm2 = nn.BatchNorm2d(32)
        self.activation = nn.ELU()
        self.avg_pool1 = nn.AvgPool2d((1, 4))
        self.dropout = nn.Dropout(0.5)
        
        # Block 3
        self.separable1 = nn.Conv2d(32, 32, (1, 16), padding=(0, 8), groups=32, bias=False)
        self.separable2 = nn.Conv2d(32, 32, (1, 1), bias=False)
        self.batchnorm3 = nn.BatchNorm2d(32)
        self.avg_pool2 = nn.AvgPool2d((1, 4))
        
        with torch.no_grad():
            mock_input = torch.zeros(1, 1, channels, samples)
            out = self.conv1(mock_input)
            out = self.batchnorm1(out)
            out = self.depthwise1(out)
            out = self.batchnorm2(out)
            out = self.activation(out)
            out = self.avg_pool1(out)
            out = self.dropout(out)
            out = self.separable1(out)
            out = self.separable2(out)
            out = self.batchnorm3(out)
            out = self.activation(out)
            out = self.avg_pool2(out)
            out = self.dropout(out)
            self.flatten_dim = out.numel()
            
        self.fc1 = nn.Linear(self.flatten_dim, 2)

model = EEGNet()
print("Flatten dim:", model.flatten_dim)
