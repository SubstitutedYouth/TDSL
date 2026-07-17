import torch

from imports import *
from models2.v14.model_parts.MultiHeadAttention import MultiHeadSelfAttention, FeatureMultiHeadSelfAttention, mHC_MultiHeadAttention
from typing import List, Tuple, Optional



class SelectiveAttentionAlign(nn.Module):
    def __init__(self, n_layer=7, dim=512, n_head=8, dropout=0.1):
        super().__init__()
        self.n_layer = n_layer
        self.dim = dim
        self.n_head = n_head
        self.dropout = dropout

        self.in_layers = nn.ModuleList()
        self.out_layers = nn.ModuleList()

        for i_layer in range(self.n_layer):
            self.in_layers.append(
                mHC_MultiHeadAttention(dim=self.dim, n_head=self.n_head, dropout=self.dropout)
            )
            self.out_layers.append(
                mHC_MultiHeadAttention(dim=self.dim, n_head=self.n_head, dropout=self.dropout)
            )

    def forward(self, feature, real_class_embeddings, spoof_class_embeddings, label=None):
        device = feature.device
        if self.training:
            # find most similar text embedding according to its ground truth label
            feature_expand = feature.unsqueeze(1)  # [b, 1, 512]
            real_embedding_expand = real_class_embeddings.unsqueeze(0)  # [1, n, 512]
            spoof_embedding_expand = spoof_class_embeddings.unsqueeze(0)
            # if real, find in real embeddings
            # auto expand in cosine similarity
            real_similarity = F.cosine_similarity(feature_expand, real_embedding_expand, dim=-1)  # [b, n]
            _real_similarity, real_indices = torch.max(real_similarity, dim=1)  # [b]
            # if spoof, find in spoof embeddings
            spoof_similarity = F.cosine_similarity(feature_expand, spoof_embedding_expand, dim=-1)
            _spoof_similarity, spoof_indices = torch.max(spoof_similarity, dim=1)  # [b]

            assert label is not None
            mask: torch.Tensor = torch.eq(label, torch.ones_like(label))  # [b] bool
            #                             # (label == 1)

            # sum the similarity
            real_similarity = torch.sum(real_similarity, dim=-1)  # [b]
            spoof_similarity = torch.sum(spoof_similarity, dim=-1)  # [b]
            # if the sample is real, then force its similarity with spoof texts to zero
            # then force its distance to real texts to zero
            # if the sample is spoof, then force its similarity with real texts to zero
            # then force its distance to spoof texts to zero
            n_real = real_class_embeddings.shape[0]
            n_spoof = spoof_class_embeddings.shape[0]

            masked_similarity = torch.where(
                mask,
                spoof_similarity / n_spoof,
                real_similarity / n_real
            )

            masked_distance = torch.where(
                mask,
                1 - real_similarity / n_real,
                1 - spoof_similarity / n_spoof
            )

            loss = []

            # get the corresponding text embeddings
            max_real_embeddings = real_class_embeddings[real_indices]  # [b, 512]
            max_spoof_embeddings = spoof_class_embeddings[spoof_indices]  # [b, 512]

            tmp_feature = [feature.unsqueeze(1)]  # [b, 1, 512]
            tmp_text_real = [max_real_embeddings.unsqueeze(1)]
            tmp_text_spoof = [max_spoof_embeddings.unsqueeze(1)]
            for i_layer in range(self.n_layer):
                real_text_embedding_out, loss1 = self.in_layers[i_layer](tmp_text_real[-1])
                spoof_text_embedding_out, loss2 = self.in_layers[i_layer](tmp_text_spoof[-1])
                feature_out, loss3 = self.in_layers[i_layer](tmp_feature[-1])

                tmp_text_real.append(real_text_embedding_out)
                tmp_text_spoof.append(spoof_text_embedding_out)
                tmp_feature.append(feature_out)

                loss.append(loss1)
                loss.append(loss2)
                loss.append(loss3)


            for i_layer in range(self.n_layer):
                real_text_embedding_out = tmp_text_real[self.n_layer - i_layer - 1]
                spoof_text_embedding_out = tmp_text_spoof[self.n_layer - i_layer - 1]
                feature_out, loss1 = self.out_layers[self.n_layer - i_layer - 1](tmp_feature[self.n_layer - i_layer])

                feature_out += tmp_feature[self.n_layer - i_layer - 1]
                loss.append(loss1)

                tmp_text_real.append(real_text_embedding_out)
                tmp_text_spoof.append(spoof_text_embedding_out)
                tmp_feature.append(feature_out)

            # calculate loss

            # initial align
            loss.append(masked_distance.sum())
            loss.append(masked_similarity.sum())

            # layers' align
            # no need for index[0], cuz the same as initial align
            # tmp_feature = torch.stack(tmp_feature, dim=0).squeeze(-2)  # [n_layer, b, 512]
            # tmp_text_real = torch.stack(tmp_text_real, dim=0).squeeze(-2)  # [n_layer, b, 512]
            # tmp_text_spoof = torch.stack(tmp_text_spoof, dim=0).squeeze(-2)
            # layer_align_loss = self.calculate_loss(features, tmp_text, label)
            # loss.append(layer_align_loss)

            loss = torch.stack(loss, dim=0).sum()

            return tmp_feature, tmp_text_real, tmp_text_spoof, loss

        else:
            tmp_feature = [feature.unsqueeze(1)]  # [b, 1, 512]
            for i_layer in range(self.n_layer):
                feature_out, _ = self.in_layers[i_layer](tmp_feature[-1])
                tmp_feature.append(feature_out)

            for i_layer in range(self.n_layer):
                feature_out = tmp_feature[self.n_layer - i_layer - 1] + self.out_layers[self.n_layer - i_layer - 1](tmp_feature[self.n_layer - i_layer])[0]
                tmp_feature.append(feature_out)
            # features = torch.stack(tmp_feature, dim=0).squeeze(-2)  # [n_layer, b, 512]
            return tmp_feature, None, None, None

    @staticmethod
    def calculate_loss(feature, text, label: torch.Tensor):  # feature, text : [n_layer, b, 512] ;;; label : [b]

        similarity = F.cosine_similarity(feature, text, dim=-1)  # [n_layer, b]

        return (1 - similarity).sum()



class SelectiveAttentionAlignMoE(nn.Module):
    """
    Fully optimized MoE using only tensor operations.
    """

    def __init__(
            self,
            # SelectiveAttentionAlign args
            n_layer: int = 7,
            dim: int = 512,
            n_head: int = 8,
            dropout: float = 0.1,

            # MoE args
            num_experts: int = 32,
            top_k: int = 4,
            noise_epsilon: float = 0.10,
            add_noise_to_gating: bool = True
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.dim = dim
        self.noise_epsilon = noise_epsilon
        self.add_noise_to_gating = add_noise_to_gating

        # Create experts
        self.experts = nn.ModuleList([
            SelectiveAttentionAlign(n_layer, dim, n_head, dropout)
            for _ in range(num_experts)
        ])

        # Gating network
        self.gate = nn.Linear(dim, num_experts)

        # Auxiliary loss for load balancing
        self.balance_loss = 0.0

    def forward(
            self,
            feature: torch.Tensor,
            label: Optional[torch.Tensor] = None,
            real_class_embeddings: Optional[torch.Tensor] = None,
            spoof_class_embeddings: Optional[torch.Tensor] = None
    ):
        batch_size = feature.shape[0]

        # Gating
        gate_logits = self.gate(feature)  # [b, num_experts]
        if self.training and self.add_noise_to_gating:
            noise = torch.randn_like(gate_logits) * self.noise_epsilon
            gate_logits = gate_logits + noise

        # Get top-k experts and weights
        gate_scores = F.softmax(gate_logits, dim=-1)
        top_k_weights, top_k_indices = torch.topk(gate_scores, self.top_k, dim=-1)  # [b, TopK]

        # Normalize weights
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-6)

        # Create mask for top-k experts
        top_k_mask = F.one_hot(top_k_indices, num_classes=self.num_experts).float()

        # Calculate load balancing loss
        self.balance_loss = self._load_balancing_loss(gate_scores, top_k_mask)

        if self.training and label is not None:
            # Training mode
            return self._forward_train_optimized(
                feature, label, real_class_embeddings, spoof_class_embeddings,
                batch_size, top_k_weights, top_k_indices
            )
        else:
            # Inference mode
            return self._forward_inference_optimized(
                feature, batch_size, top_k_weights, top_k_indices
            )

    def _forward_train_optimized(
            self,
            feature: torch.Tensor,
            label: torch.Tensor,
            real_class_embeddings: torch.Tensor,
            spoof_class_embeddings: torch.Tensor,
            batch_size: int,
            top_k_weights: torch.Tensor,
            top_k_indices: torch.Tensor
    ):
        # 存储每个专家的多层输出
        expert_features = []  # [num_experts, n_layer, b, dim]
        expert_text_reals = []  # [num_experts, n_layer, b, dim]
        expert_text_spoofs = []  # [num_experts, n_layer, b, dim]

        for expert_idx, expert in enumerate(self.experts):
            mask = (top_k_indices == expert_idx).any(dim=1)  # [b]
            if mask.any():
                assigned_indices = torch.where(mask)[0]
                expert_input = feature[assigned_indices]
                expert_label = label[assigned_indices]

                # 调用专家，获得多层输出
                features, text_real, text_spoof = expert(
                    expert_input,
                    expert_label,
                    real_class_embeddings,
                    spoof_class_embeddings
                )  # 每个形状: [n_layer, sub_b, dim]
                n_layer = features.shape[0]
                sub_b = features.shape[1]

                # 创建全批次的多层张量
                full_features = torch.zeros(n_layer, batch_size, self.dim, device=feature.device)
                full_text_real = torch.zeros(n_layer, batch_size, self.dim, device=feature.device)
                full_text_spoof = torch.zeros(n_layer, batch_size, self.dim, device=feature.device)

                full_features[:, assigned_indices] = features
                full_text_real[:, assigned_indices] = text_real
                full_text_spoof[:, assigned_indices] = text_spoof
            else:
                # 没有样本分配给该专家，创建零张量
                n_layer = self.experts[0].n_layer * 2 + 1  # 假设所有专家层数相同
                full_features = torch.zeros(n_layer, batch_size, self.dim, device=feature.device)
                full_text_real = torch.zeros(n_layer, batch_size, self.dim, device=feature.device)
                full_text_spoof = torch.zeros(n_layer, batch_size, self.dim, device=feature.device)

            expert_features.append(full_features)  # [n_layer, b, dim]
            expert_text_reals.append(full_text_real)
            expert_text_spoofs.append(full_text_spoof)

        # 将所有专家的输出堆叠为 [num_experts, n_layer, b, dim]
        expert_features = torch.stack(expert_features, dim=0)
        expert_text_reals = torch.stack(expert_text_reals, dim=0)
        expert_text_spoofs = torch.stack(expert_text_spoofs, dim=0)

        # 对每个样本选择 top‑k 专家的输出并进行加权组合
        n_layer = expert_features.shape[1]
        # 重排维度为 [n_layer, b, num_experts, dim]
        expert_features_perm = expert_features.permute(1, 2, 0, 3)
        expert_text_reals_perm = expert_text_reals.permute(1, 2, 0, 3)
        expert_text_spoofs_perm = expert_text_spoofs.permute(1, 2, 0, 3)

        batch_indices = torch.arange(batch_size, device=feature.device)[:, None].expand(-1, top_k_indices.shape[-1])  # [b, top_k]
        # 选择每个样本每个层对应的 top‑k 专家输出
        selected_features = expert_features_perm[:, batch_indices, top_k_indices]  # [n_layer, b, top_k, dim]
        selected_text_reals = expert_text_reals_perm[:, batch_indices, top_k_indices]  # [n_layer, b, top_k, dim]
        selected_text_spoofs = expert_text_spoofs_perm[:, batch_indices, top_k_indices]  # [n_layer, b, top_k, dim]

        # 加权组合
        weights_expanded = top_k_weights.unsqueeze(0).unsqueeze(-1)  # [1, b, top_k, 1]
        combined_features = (selected_features * weights_expanded).sum(dim=2)  # [n_layer, b, dim]
        combined_text_reals = (selected_text_reals * weights_expanded).sum(dim=2)  # [n_layer, b, dim]
        combined_text_spoofs = (selected_text_spoofs * weights_expanded).sum(dim=2)  # [n_layer, b, dim]

        # 返回组合后的多层特征、两个文本，以及平衡负载loss
        return combined_features, combined_text_reals, combined_text_spoofs, self.balance_loss

    def _forward_inference_optimized(self, feature, batch_size, top_k_weights, top_k_indices):
        # 存储每个专家的多层特征
        expert_features = []  # [num_experts, n_layer, b, dim]

        for expert_idx, expert in enumerate(self.experts):
            mask = (top_k_indices == expert_idx).any(dim=1)  # [b]
            if mask.any():
                assigned_indices = torch.where(mask)[0]
                expert_input = feature[assigned_indices]

                # 调用专家，获得多层特征（文本返回 None，忽略）
                expert_feats, _, _ = expert(
                    expert_input,
                    None,
                    None,
                    None
                )  # expert_feats shape: [n_layer, sub_b, dim]
                n_layer = expert_feats.shape[0]

                # 创建全批次的多层张量
                full_feats = torch.zeros(n_layer, batch_size, self.dim, device=feature.device)
                full_feats[:, assigned_indices] = expert_feats
            else:
                # 没有样本分配给该专家，创建零张量
                n_layer = self.experts[0].n_layer * 2 + 1  # 假设所有专家层数相同
                full_feats = torch.zeros(n_layer, batch_size, self.dim, device=feature.device)

            expert_features.append(full_feats)  # [n_layer, b, dim]

        # 将所有专家的输出堆叠为 [num_experts, n_layer, b, dim]
        expert_features = torch.stack(expert_features, dim=0)

        # 对每个样本选择 top‑k 专家的输出并进行加权组合
        n_layer = expert_features.shape[1]
        # 重排维度为 [n_layer, b, num_experts, dim]
        expert_features_perm = expert_features.permute(1, 2, 0, 3)

        # 扩展 top_k 索引到各层
        batch_indices = torch.arange(batch_size, device=feature.device)[:, None].expand(-1, top_k_indices.shape[-1])  # [b, top_k]
        # 选择每个样本每个层对应的 top‑k 专家输出
        selected_features = expert_features_perm[:, batch_indices, top_k_indices]  # [n_layer, b, top_k, dim]

        # 加权组合
        weights_expanded = top_k_weights.unsqueeze(0).unsqueeze(-1)  # [1, b, top_k, 1]
        combined_features = (selected_features * weights_expanded).sum(dim=2)  # [n_layer, b, dim]

        # 返回组合后的多层特征，文本均为 None, loss无意义（正在测试流程）
        return combined_features, None, None, None

    def _load_balancing_loss(
            self,
            gate_scores: torch.Tensor,
            top_k_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate load balancing loss to encourage uniform expert utilization.

        Args:
            gate_scores: Gating scores [batch_size, num_experts]
            top_k_mask: Mask indicating selected experts [batch_size, top_k, num_experts]

        Returns:
            Load balancing loss
        """
        # Calculate fraction of tokens routed to each expert
        tokens_per_expert = top_k_mask.sum(dim=(0, 1))  # [num_experts]
        fraction_per_expert = tokens_per_expert / (tokens_per_expert.sum() + 1e-6)

        # Calculate average gating score per expert
        avg_gating_score = gate_scores.mean(dim=0)  # [num_experts]

        # Load balancing loss (dot product)
        load_balancing_loss = (fraction_per_expert * avg_gating_score).sum()

        return load_balancing_loss

if __name__ == "__main__":
    s = SelectiveAttentionAlign()
    feature = torch.randn([24, 512])
    label = torch.randint(0, 2, [24])
    real_class_embeddings = torch.randn([16, 512])
    spoof_class_embeddings = torch.randn([42, 512])
    f, loss = s(feature, label, real_class_embeddings, spoof_class_embeddings)
