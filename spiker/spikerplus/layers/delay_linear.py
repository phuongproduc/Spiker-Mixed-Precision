import torch
import torch.nn as nn
import math

class DelayLinear(nn.Module):
    def __init__(self, in_features, out_features, max_delay=20, bias=False, delay_init='uniform'):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.max_delay = max_delay

        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)

        if delay_init == 'uniform':
            self.delay = nn.Parameter(torch.rand(out_features, in_features) * (max_delay - 1))
        else:
            self.delay = nn.Parameter(torch.zeros(out_features, in_features))

        self.reset_parameters()
        self.register_buffer('history', None)

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x, step):
        batch_size = x.size(0)
        device = x.device

        if self.history is None or self.history.shape[1] != batch_size:
            self.history = torch.zeros(self.max_delay + 1, batch_size, self.in_features, device=device)

        # cập nhật buffer
        self.history = torch.cat([x.unsqueeze(0), self.history[:-1]], dim=0)

        delay_rounded = torch.round(self.delay).long().clamp(0, self.max_delay)

        out = torch.zeros(batch_size, self.out_features, device=device)
        for o in range(self.out_features):
            d = delay_rounded[o]  # (in_features,)
            # lấy giá trị đã trễ
            delayed = self.history[d, 
                                   torch.arange(batch_size, device=device).unsqueeze(1),
                                   torch.arange(self.in_features, device=device).unsqueeze(0).expand(batch_size, -1)]
            out[:, o] = torch.sum(delayed * self.weight[o].unsqueeze(0), dim=1)

        if self.bias is not None:
            out += self.bias

        return out