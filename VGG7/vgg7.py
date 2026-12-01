import torch
import torch.nn as nn


class VGG7(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 128, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(128)

        self.conv2 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(128)

        self.conv3 = nn.Conv2d(128, 256, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(256)

        self.conv4 = nn.Conv2d(256, 256, 3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(256)

        self.conv5 = nn.Conv2d(256, 512, 3, padding=1, bias=False)
        self.bn5 = nn.BatchNorm2d(512)

        self.conv6 = nn.Conv2d(512, 512, 3, padding=1, bias=False)
        self.bn6 = nn.BatchNorm2d(512)

        self.pool = nn.MaxPool2d(2, 2)
        self.activation = nn.Hardtanh()

        self.fc1 = nn.Linear(512 * 4 * 4, 1024, bias=False)
        self.bn7 = nn.BatchNorm1d(1024)

        self.fc2 = nn.Linear(1024, num_classes, bias=False)

    def forward(self, x):

        x = self.activation(self.bn1(self.conv1(x)))

        x = self.pool(self.conv2(x))
        x = self.activation(self.bn2(x))

        x = self.activation(self.bn3(self.conv3(x)))

        x = self.pool(self.conv4(x))
        x = self.activation(self.bn4(x))

        x = self.activation(self.bn5(self.conv5(x)))

        x = self.pool(self.conv6(x))
        x = self.activation(self.bn6(x))

        x = torch.flatten(x, 1)

        x = self.activation(self.bn7(self.fc1(x)))

        x = self.fc2(x)

        return x