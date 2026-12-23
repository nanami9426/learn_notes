import torch

import torch.nn as nn
import torch.nn.functional as F

from torch.nn.utils.parametrizations import weight_norm

class DeepSDFDecoder(nn.Module):

    def __init__(self, latent_dim=256):

        super().__init__()

        input_dim = latent_dim + 3

        self.layers = nn.ModuleList([

            weight_norm(nn.Linear(input_dim, 512)),

            weight_norm(nn.Linear(512, 512)),

            weight_norm(nn.Linear(512, 512)),

            weight_norm(nn.Linear(512, 512 - input_dim)),

            weight_norm(nn.Linear(512, 512)),

            weight_norm(nn.Linear(512, 512)),

            weight_norm(nn.Linear(512, 512)),

            weight_norm(nn.Linear(512, 512)),

        ])

        self.output_layer = nn.Linear(512, 1)

        self.dropout = nn.Dropout(p=0.2)


    def forward(self, x):

        original_input = x

        for i, layer in enumerate(self.layers):

            # 在第五个隐藏层之前加入跳跃连接
            if i == 4:

                x = torch.cat(
                    [x, original_input],
                    dim=1
                )

            x = layer(x)

            x = F.relu(x)

            x = self.dropout(x)

        x = self.output_layer(x)

        x = torch.tanh(x)

        return x