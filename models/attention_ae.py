import torch
from torch import nn
from torch.nn import init

class Reshape(nn.Module):
    def __init__(self, *args):
        super(Reshape, self).__init__()
        self.shape = args

    def forward(self, x):
        return x.view((x.size(0),) + self.shape)


class SEAttention(nn.Module):
    def __init__(self, channel=16, reduction=2):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class autoencoder_attention_n(nn.Module):
    def __init__(self, w, h, n):
        super(autoencoder_attention_n, self).__init__()
        self.n = n
        
        # Calcul de la taille du tenseur aplati avant le bottleneck
        self.flat_features = int(8 * (w / 16) * (h / 16))

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=1, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(2, stride=2),
            SEAttention(16, 2), 
            
            nn.Conv2d(16, 8, 3, stride=1, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(2, stride=2),

            nn.Conv2d(8, 8, 3, stride=1, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(2, stride=2),

            nn.Conv2d(8, 8, 3, stride=1, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(2, stride=2),
            
            Reshape(self.flat_features),
            nn.Linear(self.flat_features, self.n)
        )

        self.decoder = nn.Sequential(
            nn.Linear(self.n, self.flat_features),
            Reshape(8, int(w / 16), int(h / 16)),
            
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(8, 8, 3, stride=1, padding=1),
            nn.Tanh(),

            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(8, 8, 3, stride=1, padding=1),
            nn.Tanh(),
            
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(8, 16, 3, stride=1, padding=1),
            nn.Tanh(),
            
            nn.Upsample(scale_factor=2, mode='nearest'),
            SEAttention(16, 2), # Attention
            nn.Conv2d(16, 1, 3, stride=1, padding=1)
        )

    def forward(self, x):
        encode = self.encoder(x)
        decode = self.decoder(encode)
        return encode, decode