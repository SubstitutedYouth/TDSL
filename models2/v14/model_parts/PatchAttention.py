from imports import *
from models2.v14.model_parts.MultiHeadAttention import FeatureMultiHeadSelfAttention
from tools.RMSNorm import RMSNorm
from models2.v14.model_parts.MoE import MoE
flag_checkpoint = False


class PatchFeatureDenoise(nn.Module):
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


class SemanticPatchCluster(nn.Module):

    def __init__(self, patch_dim=768, text_dim=512):
        super().__init__()
        self.denoise = PatchFeatureDenoise(d_model=512, n_head=8, dropout=0.1)
        self.feature_proj = nn.Sequential(
            nn.Conv1d(196, 196, 1),
            nn.Linear(patch_dim, 512),
            nn.ReLU(),
            nn.Linear(512, text_dim),
        )
        self.net = MoE(dim=text_dim)
        self.ln1 = nn.LayerNorm(text_dim)
        self.ln2 = nn.LayerNorm(text_dim)

    def forward(self, patch_embeddings: torch.Tensor,
                domain_patch_embeddings: torch.Tensor,
                label: torch.Tensor,
                real_class_embeddings: torch.Tensor,
                spoof_class_embeddings: torch.Tensor
                ):

        b, n_patches, patch_dim = patch_embeddings.shape
        # proj
        if flag_checkpoint:
            patch_feature = checkpoint(self.feature_proj, patch_embeddings)  # [b, 196, 512]
            domain_patch_feature = checkpoint(self.feature_proj, domain_patch_embeddings)
        else:
            patch_feature = self.feature_proj(patch_embeddings)  # [b, 196, 512]
            domain_patch_feature = self.feature_proj(domain_patch_embeddings)

        patch_feature = self.denoise(self.ln1(patch_feature), self.ln1(domain_patch_feature),
                                     self.ln1(domain_patch_feature), self.ln1(domain_patch_feature), self.ln1(domain_patch_feature))
        patch_feature, loss, _, _ = self.net(self.ln2(patch_feature))

        # anchor
        real_anchor = real_class_embeddings.mean(0)  # [512]
        spoof_anchor = spoof_class_embeddings.mean(0)

        # cosine sim
        real_cos_sim = F.cosine_similarity(patch_feature, real_anchor.unsqueeze(0).unsqueeze(0), dim=-1)  # [b, 196]
        real_cos_sim = F.sigmoid(real_cos_sim)
        real_feature = (patch_feature * real_cos_sim.unsqueeze(-1)).sum(dim=1)  # [b, 512]

        spoof_cos_sim = F.cosine_similarity(patch_feature, spoof_anchor.unsqueeze(0).unsqueeze(0), dim=-1)  # [b, 196]
        spoof_cos_sim = F.sigmoid(spoof_cos_sim)
        spoof_feature = (patch_feature * spoof_cos_sim.unsqueeze(-1)).sum(dim=1)  # [b, 512]

        real_mean_sim = real_cos_sim.mean(dim=1)  # [b]
        spoof_mean_sim = spoof_cos_sim.mean(dim=1)  # [b]
        confidence = torch.abs(real_mean_sim - spoof_mean_sim)

        if self.training:
            label = label.eq(torch.ones([b], device=patch_embeddings.device)).unsqueeze(-1)  # [b, 1]
            out_feature = torch.where(
                label,
                real_feature,
                spoof_feature
            )

            return out_feature, confidence, loss

        else:
            # 归一化权重
            total_weight = real_mean_sim + spoof_mean_sim
            real_weight = real_mean_sim / total_weight  # [b]
            spoof_weight = spoof_mean_sim / total_weight  # [b]
            # 特征融合
            out_feature = real_feature * real_weight.unsqueeze(-1) + spoof_feature * spoof_weight.unsqueeze(-1)

            return out_feature, confidence, loss

