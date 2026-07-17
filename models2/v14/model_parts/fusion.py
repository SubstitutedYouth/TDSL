from imports import *
from models2.v14.model_parts.MultiHeadAttention import MultiHeadSelfAttention, FeatureMultiHeadSelfAttention
from tools.RMSNorm import RMSNorm
from models2.v14.model_parts.MoE import MoE


class Fusion(nn.Module):
    def __init__(self, dim=512, num_modal=3):
        super().__init__()
        self.attn = MultiHeadDomainDiffAttention(d_model=dim, n_head=16)
        self.net = MoE(dim=dim)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim * num_modal, dim)

    def forward(self, x, d_x):
        x1 = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x), self.ln1(d_x), self.ln1(d_x))
        x2, aux_loss, _, _ = self.net(self.ln2(x1))
        x = x + x1 + x2

        b, _, _ = x.size()
        x = x.view(b, -1)
        x = self.proj(x)
        return x, aux_loss

class MultiHeadDomainDiffAttention(nn.Module):
    def __init__(self, d_model=512, n_head=8, dropout=0.1):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head

        self.temperature = d_model ** 0.5

        self.w_qs = nn.Linear(d_model, d_model, bias=False)
        self.w_ks = nn.Linear(d_model, d_model, bias=False)
        self.w_vs = nn.Linear(d_model, d_model, bias=False)
        self.w_dqs = nn.Linear(d_model, d_model, bias=False)
        self.w_dks = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * 12)
        self.lambda_q1 = nn.Parameter(torch.zeros(d_model, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(d_model, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(d_model, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(d_model, dtype=torch.float32).normal_(mean=0, std=0.1))

        self.ln = RMSNorm(d_model, eps=1e-5)

    def forward(self, q, k, v, domain_q, domain_k):
        n_head = self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)
        len_d = domain_q.size(1)

        q = self.w_qs(q).view(sz_b, len_q, n_head, -1)  # [b,N,h,d]
        k = self.w_ks(k).view(sz_b, len_k, n_head, -1)  # [b,N,h,d]
        v = self.w_vs(v).view(sz_b, len_v, n_head, -1)  # [b,N,h,d]
        dq = self.w_dqs(domain_q).view(sz_b, len_d, n_head, -1)  # [b,N,h,d]
        dk = self.w_dks(domain_k).view(sz_b, len_d, n_head, -1)  # [b,N,h,d]

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # [b,h,N,d]
        dq, dk = dq.transpose(1, 2), dk.transpose(1, 2)

        a = torch.matmul(q / self.temperature, k.transpose(2, 3))  # [b,h,N,N]
        W = self.dropout(F.softmax(a, dim=-1))

        da = torch.matmul(dq / self.temperature, dk.transpose(2, 3))
        dW = self.dropout(F.softmax(da, dim=-1))

        lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()).type_as(q)
        lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()).type_as(q)
        lambda_full = lambda_1 - lambda_2 + self.lambda_init

        W = W - lambda_full * dW

        out = torch.matmul(W, v)  # [b,h,N,d]
        out = out.transpose(1, 2).contiguous().view(sz_b, len_q, -1)  # [b,N,d]
        out = self.ln(out)
        out = out * (1 - self.lambda_init)

        return out


