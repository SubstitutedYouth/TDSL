from imports import *
from models2.v14.model_parts.stMoE.stMoE import GEGLU, TopNGating, MixtureOfExpertsReturn, Experts
from tools.RMSNorm import RMSNorm
from torch import einsum


class ConstExpert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.const = nn.Parameter(torch.empty(dim).normal_(std=0.02))

    def forward(self, x):
        return self.const.expand(x.size(0), x.size(1), -1)


class Expert(nn.Module):
    def __init__(self, dim=512, hidden_mult=4):
        super().__init__()
        dim_hidden = int(dim * hidden_mult * 2 / 3)
        self.net = nn.Sequential(
            RMSNorm(dim=dim),
            nn.Linear(dim, dim_hidden * 2),
            GEGLU(dim_hidden),
            nn.Linear(dim_hidden, dim)
        )

    def forward(self, x):
        return self.net(x)


class MoE(nn.Module):
    def __init__(self,
                 dim,
                 num_experts=4,
                 expert_hidden_mult=4,
                 threshold_train=0.2,
                 threshold_eval=0.2,
                 capacity_factor_train=1.25,
                 capacity_factor_eval=2.,
                 gating_top_n=2,
                 balance_loss_coef=1e-2,
                 router_z_loss_coef=1e-3,
                 straight_through_dispatch_tensor=True,
                 differentiable_topk=False,
                 differentiable_topk_fused=True,
                 is_distributed=None,
                 allow_var_seq_len=False
                 ):
        super().__init__()
        self.dim = dim
        self.num_experts = num_experts

        # experts = [copy.deepcopy(mlp) for _ in range(num_experts)]
        experts = [
            Expert(dim=dim),
            Expert(dim=dim),
            Expert(dim=dim),
            Expert(dim=dim),
            ConstExpert(dim=dim),
            ConstExpert(dim=dim),
            ConstExpert(dim=dim),
        ]

        self.gate = TopNGating(
            dim,
            top_n=gating_top_n,
            num_gates=len(experts),
            straight_through_dispatch_tensor=straight_through_dispatch_tensor,
            differentiable_topk=differentiable_topk,
            threshold_train=threshold_train,
            threshold_eval=threshold_eval,
            capacity_factor_train=capacity_factor_train,
            capacity_factor_eval=capacity_factor_eval
        )

        self.experts = Experts(
            experts,
            is_distributed=is_distributed,
            allow_var_seq_len=allow_var_seq_len
        )

        self.balance_loss_coef = balance_loss_coef
        self.router_z_loss_coef = router_z_loss_coef

    def forward(
            self,
            x,
            noise_gates=False,
            noise_mult=1.
    ):
        dispatch_tensor, combine_tensor, balance_loss, router_z_loss = self.gate(x, noise_gates=noise_gates,
                                                                                 noise_mult=noise_mult)

        # dispatch

        expert_inputs = einsum('b n d, b n e c -> b e c d', x, dispatch_tensor)

        # feed the expert inputs through the experts.

        expert_outputs = self.experts(expert_inputs)

        # combine

        output = einsum('b e c d, b n e c -> b n d', expert_outputs, combine_tensor)

        # losses

        weighted_balance_loss = balance_loss * self.balance_loss_coef
        weighted_router_z_loss = router_z_loss * self.router_z_loss_coef

        # combine the losses

        total_aux_loss = weighted_balance_loss + weighted_router_z_loss

        return MixtureOfExpertsReturn(output, total_aux_loss, balance_loss, router_z_loss)
