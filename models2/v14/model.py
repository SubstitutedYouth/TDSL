import torch

from imports import *
import clip.clip
from tools.RMSNorm import RMSNorm
from project_config2 import model_config as config
from models2.v14.text import spoof_templates, real_templates, attack_descriptions, real_descriptions, real_descriptions_2
from models2.v14.model_parts.fusion import Fusion
from models2.v14.model_parts.MoE import MoE
from models2.v14.model_parts.SelectiveAttentionAlign import SelectiveAttentionAlign, SelectiveAttentionAlignMoE
from models2.v14.model_parts.PatchAttention import SemanticPatchCluster
from models2.v14.model_parts.MultiHeadAttention import mHC_MultiHeadAttention


class Classifier(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.net = MoE(dim=dim)
        self.proj = nn.Linear(dim, 2)

    def forward(self, x):  # [b, d]
        x = x.unsqueeze(1)
        x, aux_loss, _, _ = self.net(x)
        x = self.proj(x).squeeze(1)
        return x, aux_loss


class model(nn.Module):
    def __init__(self):
        super().__init__()
        self.first_device = 'cuda:' + str(config.first_device)
        self.clip, _ = clip.load("ViT-B/16", self.first_device, download_root="/data/chiqingyong/projects/project/clip/data")
        self.clip.to(torch.float32)
        self.dtype = torch.float32

        self.fuse = Fusion(dim=512, num_modal=3)
        # self.align = SelectiveAttentionAlign(n_layer=8, dim=512, n_head=8, dropout=config.attn_drop_rate)
        # self.align = SelectiveAttentionAlignMoE(
        #     n_layer=config.n_layer, dim=512, n_head=8, dropout=config.attn_drop_rate,
        #     num_experts=config.n_experts, top_k=config.topK
        # )
        self.align = SelectiveAttentionAlign(n_layer=config.n_layer, dim=512, n_head=8, dropout=config.attn_drop_rate)

        # patch feature
        self.patch_attention = SemanticPatchCluster(patch_dim=768, text_dim=512)

        # classify
        self.classifier = Classifier(dim=512)
        self.classifier2 = Classifier(dim=512)

        # fuse judge
        self.fuse_attn = mHC_MultiHeadAttention(dim=1024, n_head=8, dropout=config.drop_rate)
        self.fuse_judge = nn.Sequential(
            nn.Linear(1024, 1024//2, bias=False),
            nn.ReLU(),
            nn.Linear(1024//2, 2, bias=False),
            nn.Softmax()  # weight
        )

        # frozen
        # for p in self.clip.parameters():
        #     p.require_grads = False

        # for p in self.clip.visual.parameters():
        #     p.require_grads = True



    def forward(self, input1, input2, input3, label=None, domain=None):
        # text encode
        spoof_texts = clip.tokenize(attack_descriptions).cuda(device=self.first_device)  # tokenize
        real_texts = clip.tokenize(real_descriptions_2).cuda(device=self.first_device)  # tokenize
        spoof_class_embeddings = self.clip.encode_text(spoof_texts).cuda(device=self.first_device, non_blocking=True)  # [x1,d]
        real_class_embeddings = self.clip.encode_text(real_texts).cuda(device=self.first_device, non_blocking=True)

        # image encode
        rgb_image_features, rgb_patch_embeddings = self.clip.encode_image(input1)  # [B, 512], [b, 196, 768]
        depth_image_features, depth_patch_embeddings = self.clip.encode_image(input2)  # [B, 512]
        ir_image_features, ir_patch_embeddings = self.clip.encode_image(input3)  # [B, 512]

        # domain reorganize
        if self.training:
            # label smoothing
            label = label.squeeze(-1)
            one_hot_label = F.one_hot(label, num_classes=2)
            smoothing = 0.1
            smooth_label = (1.0 - smoothing) * one_hot_label + smoothing
            domain_rgb_image_features = []
            domain_depth_image_features = []
            domain_ir_image_features = []
            domain_rgb_patch_features = []
            domain_depth_patch_features = []
            domain_ir_patch_features = []
            for b1 in range(input1.size(0)):
                for b2 in range(input1.size(0)):
                    if domain[b1] == domain[b2]:
                        domain_rgb_image_features.append(rgb_image_features[b2])
                        domain_depth_image_features.append(depth_image_features[b2])
                        domain_ir_image_features.append(ir_image_features[b2])

                        domain_rgb_patch_features.append(rgb_patch_embeddings[b2])
                        domain_depth_patch_features.append(depth_patch_embeddings[b2])
                        domain_ir_patch_features.append(ir_patch_embeddings[b2])
                        break
            domain_rgb_image_features = torch.stack(domain_rgb_image_features, dim=0)
            domain_depth_image_features = torch.stack(domain_depth_image_features, dim=0)
            domain_ir_image_features = torch.stack(domain_ir_image_features, dim=0)

            domain_rgb_patch_features = torch.stack(domain_rgb_patch_features, dim=0)
            domain_depth_patch_features = torch.stack(domain_depth_patch_features, dim=0)
            domain_ir_patch_features = torch.stack(domain_ir_patch_features, dim=0)
        else:
            domain_rgb_image_features = rgb_image_features
            domain_depth_image_features = depth_image_features
            domain_ir_image_features = ir_image_features

            domain_rgb_patch_features = rgb_patch_embeddings
            domain_depth_patch_features = depth_patch_embeddings
            domain_ir_patch_features = ir_patch_embeddings

        loss = torch.zeros([1]).cuda(input1.device)
        ########################################################################
        # -------------------------------cls token---------------------------- #
        ########################################################################
        x = torch.stack([rgb_image_features, depth_image_features, ir_image_features], dim=1)  # [b,m,d]
        d_x = torch.stack([domain_rgb_image_features, domain_depth_image_features, domain_ir_image_features], dim=1)
        feature, aux_loss1 = self.fuse(x, d_x)  # [b, d]
        if self.training:
            loss += aux_loss1
        if self.training:
            # force the classifier to classify the text embeddings
            spoof_classify, loss_spoof_classify = self.classifier(spoof_class_embeddings)
            spoof_label = torch.tensor([[0.9, 0.1]]).expand(spoof_classify.size(0), -1).cuda(input1.device)
            spoof_loss = F.cross_entropy(spoof_classify, spoof_label)
            real_classify, loss_real_classify = self.classifier(real_class_embeddings)
            real_label = torch.tensor([[0.1, 0.9]]).expand(real_classify.size(0), -1).cuda(input1.device)
            real_loss = F.cross_entropy(real_classify, real_label)
            # loss += (10 * spoof_loss + loss_spoof_classify)
            # loss += (10 * real_loss + loss_real_classify)
            loss += (spoof_loss + loss_spoof_classify)
            loss += (real_loss + loss_real_classify)

        # align
        feature, real_text, spoof_text, balance_loss = self.align(feature, real_class_embeddings, spoof_class_embeddings, label)
        if self.training:
            loss += self.calculate_loss(feature, real_text, spoof_text, smooth_label) + balance_loss

        judge, loss_classify = self.classifier(feature[-1].squeeze(1))  #
        if self.training:
            loss += loss_classify
            loss += F.cross_entropy(judge, smooth_label)

        # other layers'
        other_judge = [self.classifier(feature[i].squeeze(1))[0] for i in
                       range(len(feature))]  # list: each[b, 2]
        other_judge = torch.stack(other_judge, dim=2)  # [b, 2, n_layer]
        # the reason why b is the first dim is that b being the first is convenient for DataParallel training

        ########################################################################
        # ----------------------------patch token---------------------------- #
        ########################################################################
        # feature[b, 512], confidence[b]
        rgb_feature, rgb_confidence, loss_patch1 = self.patch_attention(rgb_patch_embeddings, domain_rgb_patch_features, label, real_class_embeddings, spoof_class_embeddings)
        depth_feature, depth_confidence, loss_patch2 = self.patch_attention(depth_patch_embeddings, domain_depth_patch_features, label, real_class_embeddings, spoof_class_embeddings)
        ir_feature, ir_confidence, loss_patch3 = self.patch_attention(ir_patch_embeddings, domain_ir_patch_features, label, real_class_embeddings, spoof_class_embeddings)

        patch_feature = torch.stack([rgb_feature, depth_feature, ir_feature], dim=1)  # [b, 3, 512]
        patch_confidence = torch.stack([rgb_confidence, depth_confidence, ir_confidence], dim=1).softmax(dim=-1)  # [b, 3]
        patch_feature = (patch_feature * patch_confidence.unsqueeze(-1)).sum(dim=1)  # [b, 512]

        judge2, loss_classify = self.classifier2(patch_feature)

        if self.training:
            loss += loss_classify
            CE_loss = F.cross_entropy(judge2, smooth_label)
            loss += CE_loss + loss_patch1 + loss_patch2 + loss_patch3

        ########################################################################
        # ----------------------------FUSE JUDGE------------------------------ #
        ########################################################################
        # cat_feature = torch.cat([feature.detach(), patch_feature.detach()], dim=-1)  # [b, 1024]
        # weight = self.fuse_judge(cat_feature.unsqueeze(1)).squeeze(1)  # [b, 2]
        # final_judge = (torch.stack([judge.detach(), judge2.detach()], dim=1) * weight.unsqueeze(-1)).sum(dim=1)  # ([b, 2, 2] * [b, 2, 1]).sum(1)

        cat_feature = torch.cat([feature[-1].squeeze(1), patch_feature], dim=-1)  # [b, 1024]
        cat_feature, loss1 = self.fuse_attn(cat_feature.unsqueeze(1))
        weight = self.fuse_judge(cat_feature).squeeze(1)  # [b, 2]
        final_judge = (torch.stack([judge, judge2], dim=1) * weight.unsqueeze(-1)).sum(dim=1)  # ([b, 2, 2] * [b, 2, 1]).sum(1)
        if self.training:
            CE_loss = F.cross_entropy(final_judge, smooth_label)
            loss += CE_loss + loss1

        return {
            'MIX': final_judge,  # [b, 2]
            'loss': loss,  # [1]
            'other_judge': other_judge,  # [b, 2, n_layer],
            'features': feature[-1],  # [b, 512]
            'patch_features': patch_feature
        }

    def calculate_loss(self, feature, real_text, spoof_text, label):  # [n_layer, b, 512]
        eps = 1e-20
        # logit_scale = self.clip.logit_scale.exp()
        logit_scale = 1
        loss = torch.zeros([1]).cuda(feature[0].device)
        for i in range(len(feature)):
            layer_real_text = real_text[i].squeeze(1)  # [b, 512]
            layer_spoof_text = spoof_text[i].squeeze(1)  # [b, 512]
            layer_feature = feature[i].squeeze(1)  # [b, 512]

            layer_feature = layer_feature / (layer_feature.norm(dim=-1, keepdim=True) + eps)  # [b 512]
            layer_real_text = layer_real_text / (layer_real_text.norm(dim=-1, keepdim=True) + eps)  # [b, 512]
            layer_spoof_text = layer_spoof_text / (layer_spoof_text.norm(dim=-1, keepdim=True) + eps)  # [b, 512]

            logits_real = logit_scale * (layer_feature * layer_real_text).sum(dim=-1)  # [b]
            logits_spoof = logit_scale * (layer_feature * layer_spoof_text).sum(dim=-1)  # [b]

            loss += F.cross_entropy(torch.stack([logits_spoof, logits_real], dim=-1), label)

        return loss


    def get_init_information(self):
        info = "Model info:\n"
        model_part = self.align
        # info += f"num_experts: {model_part.num_experts}\n"
        # info += f"TopK: {model_part.top_k}\n"
        # info += f"n_heads: {model_part.experts[0].n_head}\n"
        # info += f"n_layer: {model_part.experts[0].n_layer}"

        return info



if __name__ == '__main__':
    input1 = torch.randn([24, 3, 224, 224]).cuda(config.first_device)
    input2 = torch.randn([24, 3, 224, 224]).cuda(config.first_device)
    input3 = torch.randn([24, 3, 224, 224]).cuda(config.first_device)
    label = torch.randint(0, 2, [24]).cuda(config.first_device)
    model_ = model().cuda(config.first_device)
    model_ = torch.nn.DataParallel(model_, [1, 2, 3])
    logits = model_(input1, input2, input3, label)





