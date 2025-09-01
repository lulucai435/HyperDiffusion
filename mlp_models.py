import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import distributions as dist
from torch import nn

from embedder import Embedder
from typing import Union, List, Callable



class MLP(nn.Module):
    def __init__(
        self,
        in_size,
        out_size,
        hidden_neurons,
        use_tanh=True,
        over_param=False,
        use_bias=True,
    ):
        super().__init__()
        multires = 1
        self.over_param = over_param
        if not over_param:
            self.embedder = Embedder(
                include_input=True,
                input_dims=2,
                max_freq_log2=multires - 1,
                num_freqs=multires,
                log_sampling=True,
                periodic_fns=[torch.sin, torch.cos],
            )
        self.layers = nn.ModuleList([])

        self.layers.append(nn.Linear(in_size, hidden_neurons[0], bias=use_bias))
        for i, _ in enumerate(hidden_neurons[:-1]):
            self.layers.append(
                nn.Linear(hidden_neurons[i], hidden_neurons[i + 1], bias=use_bias)
            )
        self.layers.append(nn.Linear(hidden_neurons[-1], out_size, bias=use_bias))
        self.use_tanh = use_tanh

    def forward(self, x):
        if not self.over_param:
            x = self.embedder.embed(x)
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            x = F.relu(x)
        x = self.layers[-1](x)
        if self.use_tanh:
            x = torch.tanh(x)
        return x, None


class MLP3D(nn.Module):
    def __init__(
        self,
        out_size,
        hidden_neurons,
        use_leaky_relu=False,
        use_bias=True,
        multires=10,
        output_type=None,
        move=False,
        **kwargs,
    ):
        super().__init__()
        self.embedder = Embedder(
            include_input=True,
            input_dims=3 if not move else 4,
            max_freq_log2=multires - 1,
            num_freqs=multires,
            log_sampling=True,
            periodic_fns=[torch.sin, torch.cos],
        )
        self.layers = nn.ModuleList([])
        self.output_type = output_type
        self.use_leaky_relu = use_leaky_relu
        in_size = self.embedder.out_dim
        self.layers.append(nn.Linear(in_size, hidden_neurons[0], bias=use_bias))
        for i, _ in enumerate(hidden_neurons[:-1]):
            self.layers.append(
                nn.Linear(hidden_neurons[i], hidden_neurons[i + 1], bias=use_bias)
            )
        self.layers.append(nn.Linear(hidden_neurons[-1], out_size, bias=use_bias))

    def forward(self, model_input):
        coords_org = model_input["coords"].clone().detach().requires_grad_(True)
        x = coords_org
        x = self.embedder.embed(x)
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            x = F.leaky_relu(x) if self.use_leaky_relu else F.relu(x)
        x = self.layers[-1](x)

        if self.output_type == "occ":
            # x = torch.sigmoid(x)
            pass
        elif self.output_type == "sdf":
            x = torch.tanh(x)
        elif self.output_type == "logits":
            x = x
        else:
            raise f"This self.output_type ({self.output_type}) not implemented"
        x = dist.Bernoulli(logits=x).logits

        return {"model_in": coords_org, "model_out": x}

def trunc_exp(x, max_val=15.0):
    return torch.exp(torch.clamp(x, max=max_val))

class Embedder:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.create_embedding_fn()
        
    def create_embedding_fn(self):
        d = self.kwargs['input_dims']
        max_freq = self.kwargs['max_freq_log2']
        N_freqs = self.kwargs['num_freqs']
        
        if self.kwargs['log_sampling']:
            self.freq_bands = 2.**torch.linspace(0., max_freq, steps=N_freqs)
        else:
            self.freq_bands = torch.linspace(2.**0., 2.**max_freq, steps=N_freqs)
        
        self.out_dim = d * len(self.freq_bands) * len(self.kwargs['periodic_fns'])

    def embed(self, inputs: torch.Tensor):
        outs = []
        # 遍历每个维度
        for i in range(inputs.shape[-1]):
            x = inputs[..., i]
            # 遍历频率
            for freq in self.freq_bands:
                for p_fn in self.kwargs['periodic_fns']:
                    outs.append(p_fn(x * freq * torch.pi))
        return torch.stack(outs, dim=-1)


def get_embedder(multires, include_input=False, i=0):
    if i == -1:
        return nn.Identity(), 3
    
    embed_kwargs = {
        'include_input' : include_input,
        'input_dims' : 3,
        'max_freq_log2' : multires-1,
        'num_freqs' : multires,
        'log_sampling' : True,
        'periodic_fns' : [torch.sin, torch.cos],
    }
    
    embedder_obj = Embedder(**embed_kwargs)
    embed = lambda x, eo=embedder_obj : eo.embed(x)
    return embed, embedder_obj.out_dim

class NeRF(nn.Module):
    def __init__(
        self,
        aabb: Union[torch.Tensor, List[float]],
        density_activation: Callable = lambda x: trunc_exp(x - 1),
        unbounded: bool = False,
        n_hidden_layers=3,
        n_neurons=64,
        encoding_size=24,
        **kwargs,        
    ) -> None:
        super(NeRF, self).__init__()

        if not isinstance(aabb, torch.Tensor):
            aabb = torch.tensor(aabb, dtype=torch.float32)
        self.register_buffer("aabb", aabb, persistent=False)

        self.encoder, self.embedding_dim = get_embedder(encoding_size, include_input=False)
        
        # input Linear
        self.layers = nn.ModuleList([
            nn.Linear(self.embedding_dim, n_neurons, bias=False),
        ])

        # hidden Linear
        for _ in range(n_hidden_layers - 1):
            self.layers.append(nn.Linear(n_neurons, n_neurons, bias=False))

        # output Linear
        # self.layers.append(nn.Linear(n_neurons, 4, bias=False))
        self.layers.append(nn.Linear(n_neurons, 16, bias=False))
        self.activation = torch.nn.ReLU()
        self.density_activation = density_activation 
        self.D = len(self.layers)
        self.unbounded = unbounded

    def query_density(self, positions: torch.Tensor):
        if self.unbounded:
            positions = self.contract_to_unisphere(positions)
        else:
            aabb_min, aabb_max = torch.split(self.aabb, 3, dim=-1)
            positions = (positions - aabb_min) / (aabb_max - aabb_min)
        selector = ((positions > 0.0) & (positions < 1.0)).all(dim=-1)

        encoded_positions = self.encoder(positions)
        out = encoded_positions
        for i, layer in enumerate(self.layers):
            out = layer(out)
            if i < self.D - 1:
                out = self.activation(out)
        out = out[:, :4]

        density_before_activation = out[..., 3:] 
        density = self.density_activation(density_before_activation)
        density = density * selector[..., None]
        return density

    def forward(self, positions: torch.Tensor):
        if self.unbounded:
            positions = self.contract_to_unisphere(positions)
        else:
            aabb_min, aabb_max = torch.split(self.aabb, 3, dim=-1)
            positions = (positions - aabb_min) / (aabb_max - aabb_min)
        selector = ((positions > 0.0) & (positions < 1.0)).all(dim=-1)
        encoded_positions = self.encoder(positions)

        out = encoded_positions
        # add ReLU after each Linear(except last layer)
        for i, layer in enumerate(self.layers):
            out = layer(out)
            if i < self.D - 1:
                out = self.activation(out)
        out = out[:, :4]

        rgb = torch.sigmoid(out[..., :3])  
        density_before_activation = out[..., 3:] 
        density = self.density_activation(density_before_activation)
        density = density * selector[..., None]

        return rgb, density

    def contract_to_unisphere(
        x: torch.Tensor,
        aabb: torch.Tensor,
        eps: float = 1e-6,
        derivative: bool = False,
    ):
        aabb_min, aabb_max = torch.split(aabb, 3, dim=-1)
        x = (x - aabb_min) / (aabb_max - aabb_min)
        x = x * 2 - 1  # aabb is at [-1, 1]
        mag = x.norm(dim=-1, keepdim=True)
        mask = mag.squeeze(-1) > 1

        if derivative:
            dev = (2 * mag - 1) / mag**2 + 2 * x**2 * (
                1 / mag**3 - (2 * mag - 1) / mag**4
            )
            dev[~mask] = 1.0
            dev = torch.clamp(dev, min=eps)
            return dev
        else:
            x[mask] = (2 - 1 / mag[mask]) * (x[mask] / mag[mask])
            x = x / 4 + 0.5  # [-inf, inf] is at [0, 1]
            return x
