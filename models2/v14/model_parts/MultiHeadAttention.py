import numpy
import torch

from imports import *
from tools.RMSNorm import RMSNorm
import itertools
from torch.utils.checkpoint import checkpoint
from models2.v14.model_parts.MoE import MoE

flag_checkpoint = False

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim=512, modality=3, n_head=4, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.modality = modality
        self.n_head = n_head
        self.dim_per_head = dim // n_head

        self.ln = nn.LayerNorm(dim)

        # 为每个模态创建独立的查询、键、值投影
        self.q_proj = nn.ModuleList([nn.Linear(dim, dim) for _ in range(modality)])
        self.k_proj = nn.ModuleList([nn.Linear(dim, dim) for _ in range(modality)])
        self.v_proj = nn.ModuleList([nn.Linear(dim, dim) for _ in range(modality)])

        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.ln2 = RMSNorm(self.dim)

    def forward(self, x):
        """
        x: [batch, modality, dim]
        """
        b, m, d = x.shape
        x_norm = self.ln(x)

        outputs = []
        for i in range(m):
            # 当前模态作为查询
            q = self.q_proj[i](x_norm[:, i:i + 1, :])  # [b, 1, d]
            q = q.view(b, 1, self.n_head, self.dim_per_head).transpose(1, 2)

            # 所有模态作为键和值
            k = torch.cat([self.k_proj[j](x_norm[:, j:j + 1, :]) for j in range(m)], dim=1)
            v = torch.cat([self.v_proj[j](x_norm[:, j:j + 1, :]) for j in range(m)], dim=1)

            k = k.view(b, m, self.n_head, self.dim_per_head).transpose(1, 2)  # b, head, 3, dim / head
            v = v.view(b, m, self.n_head, self.dim_per_head).transpose(1, 2)

            # 计算注意力
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.dim_per_head ** 0.5)
            attn = F.softmax(scores, dim=-1)
            attn = self.dropout(attn)

            # 加权求和
            out = torch.matmul(attn, v)  # [b, n_head, 1, dim_per_head]
            out = out.transpose(1, 2).contiguous().view(b, 1, d)
            outputs.append(out)

        out = torch.cat(outputs, dim=1)
        out = self.out_proj(out)

        return self.ln2(out + x)  # 残差连接


class FeatureMultiHeadSelfAttention(nn.Module):
    def __init__(self, dim=512, n_head=8, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.feature_heads = n_head
        self.temperature = dim ** 0.05

        # 在特征维度上做注意力，而不是模态维度
        self.ln1 = nn.LayerNorm(dim)

        # 将特征分成多个组
        self.feature_group_size = dim // n_head
        self.to_qkv = nn.Linear(dim, dim * 3)

        # 可学习的缩放因子
        self.scale = nn.Parameter(torch.ones(n_head))

        self.ln2 = RMSNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """x: [batch, 1, dim]"""
        identity = x
        b, m, d = x.shape  # m = 1
        x = self.ln1(x)

        # 将特征分成多个组，每个组内部做自注意力
        if flag_checkpoint:
            qkv = checkpoint(self.to_qkv, x).view(b, m, 3, self.feature_heads, self.feature_group_size)
        else:
            qkv = self.to_qkv(x).view(b, m, 3, self.feature_heads, self.feature_group_size)
        q, k, v = qkv.unbind(2)  # 每个: [b, m, feature_heads, feature_group_size]

        # 转置以便在特征组维度做注意力
        q = q.transpose(1, 2)  # [b, feature_heads, 1, feature_group_size]
        k = k.transpose(1, 2)  # [b, feature_heads, 1, feature_group_size]
        v = v.transpose(1, 2)  # [b, feature_heads, 1, feature_group_size]

        # 计算注意力（特征组间的注意力）
        if flag_checkpoint:
            attn = checkpoint(torch.matmul, q.transpose(-2, -1),
                              k)  # [b, feature_heads, feature_group_size, feature_group_size]
        else:
            attn = torch.matmul(q.transpose(-2, -1), k)  # [b, feature_heads, feature_group_size, feature_group_size]
        attn = attn / self.temperature * self.scale.view(1, self.feature_heads, 1, 1)  # 可学习缩放
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # 应用注意力
        if flag_checkpoint:
            out = checkpoint(torch.matmul, attn, v.transpose(-2, -1)).transpose(-2,
                                                                                -1)  # [b, feature_heads, 1, feature_group_size]
        else:
            out = torch.matmul(attn, v.transpose(-2, -1)).transpose(-2, -1)  # [b, feature_heads, 1, feature_group_size]

        out = out.transpose(1, 2).contiguous().view(b, m, d)  # [b, 1, dim]

        out = self.ln2(out)
        out = out + identity

        return out


class mHC_MultiHeadAttention(nn.Module):
    def __init__(self, dim, n_head, dropout):
        super().__init__()
        self.n = 4
        self.t_max = 20
        self.epsilon = 1e-8
        self.reduction = 2

        self.dim = dim
        self.n_head = n_head
        self.dropout = dropout

        self.RMS_norm = RMSNorm(self.dim)

        self.alpha_pre = nn.Parameter(torch.tensor([0.01]), requires_grad=True)
        self.alpha_post = nn.Parameter(torch.tensor([0.01]), requires_grad=True)
        self.alpha_res = nn.Parameter(torch.tensor([0.01]), requires_grad=True)

        self.to_H_pre = nn.Linear(self.n * self.dim, self.n, bias=True)
        self.to_H_post = nn.Linear(self.n * self.dim, self.n, bias=True)
        self.to_H_res = nn.Linear(self.n * self.dim, math.factorial(self.n), bias=True)

        # mHC-lite
        all_permutations = list(itertools.permutations(range(self.n)))
        num_perm = len(all_permutations)  # n!
        # initial a zero matrix
        self.perm_matrices = nn.Parameter(torch.zeros((num_perm, self.n, self.n), dtype=torch.float32))
        # fill "1" in each row
        for idx, perm in enumerate(all_permutations):
            # the idx-th matrix
            # perm: a tuple like (0, 1, 2, 3) or (1, 0, 2, 3)
            for row, col in enumerate(perm):
                # fill "1" at [row, col]
                self.perm_matrices[idx, row, col].data = torch.tensor(1.0)
        self.perm_matrices.requires_grad_(False)  # constant

        # the function module
        self.MHA = FeatureMultiHeadSelfAttention(dim=self.dim, n_head=self.n_head, dropout=self.dropout)
        self.MoE = MoE(self.dim)
        self.ln1 = nn.LayerNorm(self.dim)
        self.ln2 = nn.LayerNorm(self.dim)

        # channel fuse
        self.fc = nn.Sequential(
            nn.Linear(self.n * self.n, self.n * self.n // self.reduction, bias=False),
            nn.ReLU(),
            nn.Linear(self.n * self.n // self.reduction, self.n, bias=False),
            nn.Softmax()  # weight for each channel ([0,1])
        )

    def forward(self, x: torch.Tensor):  # x: [b, 1, 512]
        b, _, _ = x.shape
        x = x.expand([-1, self.n, -1])  # x: [b, n, 512]
        x = self.RMS_norm(x)
        x_input = x
        x = x.contiguous()
        x = x.view(b, self.n * self.dim)  # [b, n * 512]

        if flag_checkpoint:
            H_pre = self.alpha_pre * checkpoint(self.to_H_pre, x)  # [b, n]
            H_post = self.alpha_post * checkpoint(self.to_H_post, x)  # [b, n]
            H_res = self.alpha_res * checkpoint(self.to_H_res, x)  # [b, n!]
        else:
            H_pre = self.alpha_pre * self.to_H_pre(x)  # [b, n]
            H_post = self.alpha_post * self.to_H_post(x)  # [b, n]
            H_res = self.alpha_res * self.to_H_res(x)  # [b, n!]


        H_pre = torch.sigmoid(H_pre)
        H_post = 2 * torch.sigmoid(H_post)
        H_res = torch.softmax(H_res, dim=-1)
        H_res = torch.einsum('bi, ijk -> bjk', H_res, self.perm_matrices)  # [b, n, n]

        if flag_checkpoint:
            x_pre = checkpoint(torch.matmul, H_pre.unsqueeze(1), x_input)  # [b, 1, 512]
            x_res = checkpoint(torch.matmul, H_res, x_input)  # [b, n, 512]
        else:
            x_pre = torch.matmul(H_pre.unsqueeze(1), x_input)  # [b, 1, 512]
            x_res = torch.matmul(H_res, x_input)  # [b, n, 512]

        out1 = x_pre + self.MHA(self.ln1(x_pre))
        out2, loss, _, _ = self.MoE(self.ln2(out1))
        out = x_pre + out1 + out2

        if flag_checkpoint:
            x_post = checkpoint(torch.matmul, H_post.unsqueeze(1).transpose(1, 2), out)  # [b, n, 512]
        else:
            x_post = torch.matmul(H_post.unsqueeze(1).transpose(1, 2), out)  # [b, n, 512]

        out = x_res + x_post
        att = torch.matmul(out, out.transpose(-1, -2)).view(b, self.n * self.n)  # [b, n, n]
        if flag_checkpoint:
            att = checkpoint(self.fc, att).view(b, self.n, 1)
        else:
            att = self.fc(att).view(b, self.n, 1)
        # 2. 应用注意力进行特征重标定
        weighted_x = out * att  # [b, n, 512]
        # 3. 聚合为单通道
        out = weighted_x.sum(dim=1, keepdim=True)

        return out, loss





if __name__ == "__main__":
    input_x = torch.randn([4, 1, 512])
    mHC_MHA = mHC_MultiHeadAttention(512, 8, 0.1)
    out = mHC_MHA(input_x)






