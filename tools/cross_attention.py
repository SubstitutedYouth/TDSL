from imports import *
from torch.utils.checkpoint import checkpoint


class SpatialCrossAttention(nn.Module):
    def __init__(self, channels, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5

        # 投影层
        self.to_q = nn.Conv2d(channels, channels, 1)
        self.to_k = nn.Conv2d(channels, channels, 1)
        self.to_v = nn.Conv2d(channels, channels, 1)
        self.to_out = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.Dropout(dropout)
        )

    def forward(self, x, context):
        """
        x: [b, c, h, w] - 查询特征
        context: [b, c, h, w] - 上下文特征
        """
        b, c, h, w = x.shape

        # 生成 Q, K, V
        q = self.to_q(x)  # [b, c, h, w]
        k = self.to_k(context)  # [b, c, h, w]
        v = self.to_v(context)  # [b, c, h, w]

        # 重塑为多头形式
        q = q.view(b, self.num_heads, self.head_dim, h * w).permute(0, 1, 3, 2)  # [b, heads, h*w, head_dim]
        k = k.view(b, self.num_heads, self.head_dim, h * w).permute(0, 1, 2, 3)  # [b, heads, head_dim, h*w]
        v = v.view(b, self.num_heads, self.head_dim, h * w).permute(0, 1, 3, 2)  # [b, heads, h*w, head_dim]

        # 计算注意力权重
        attn = torch.matmul(q, k) * self.scale  # [b, heads, h*w, h*w]
        attn = F.softmax(attn, dim=-1)

        # 应用注意力
        out = torch.matmul(attn, v)  # [b, heads, h*w, head_dim]
        out = out.permute(0, 1, 3, 2).contiguous().view(b, c, h, w)  # [b, c, h, w]

        return self.to_out(out)


class DefuseCrossAttention(nn.Module):
    def __init__(self, channels, num_heads=4, dropout=0.1, enable_rank=False, rank_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.enable_rank = enable_rank
        in_channels = channels
        self.channels = channels * rank_ratio if enable_rank else channels
        channels = self.channels
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5

        # 投影层
        self.to_q = nn.Conv2d(channels, channels, 1)
        self.to_q2 = nn.Conv2d(channels, channels, 1)
        self.to_k = nn.Conv2d(channels, channels, 1)
        self.to_v = nn.Conv2d(channels, channels, 1)
        self.to_out = nn.Conv2d(in_channels, in_channels, 1)
        self.to_out2 = nn.Conv2d(in_channels, in_channels, 1)

        # rank proj
        if enable_rank:
            self.in_proj_x1 = nn.Conv2d(in_channels, channels, 1)
            self.in_proj_x2 = nn.Conv2d(in_channels, channels, 1)
            self.in_proj_context = nn.Conv2d(in_channels, channels, 1)
            self.out_proj_out = nn.Conv2d(channels, in_channels, 1)
            self.out_proj_out2 = nn.Conv2d(channels, in_channels, 1)


    def forward(self, x1, x2, context):
        """
        x: [b, c, h, w] - 查询特征
        context: [b, c, h, w] - 上下文特征
        """
        b, c, h, w = x1.shape
        # proj
        if self.enable_rank:
            x1 = self.in_proj_x1(x1)
            x2 = self.in_proj_x2(x2)
            context = self.in_proj_context(context)

        # 生成 Q, K, V
        q = self.to_q(x1)  # [b, c, h, w]
        q2 = self.to_q2(x2)
        k = self.to_k(context)  # [b, c, h, w]
        v = self.to_v(context)  # [b, c, h, w]

        # 重塑为多头形式
        q = q.view(b, self.num_heads, self.head_dim, h * w).permute(0, 1, 3, 2)  # [b, heads, h*w, head_dim]
        q2 = q2.view(b, self.num_heads, self.head_dim, h * w).permute(0, 1, 3, 2)  # [b, heads, h*w, head_dim]
        k = k.view(b, self.num_heads, self.head_dim, h * w).permute(0, 1, 2, 3)  # [b, heads, head_dim, h*w]
        v = v.view(b, self.num_heads, self.head_dim, h * w).permute(0, 1, 3, 2)  # [b, heads, h*w, head_dim]

        # attn cal
        # create a fun to decrease(checkpoint) the gpu memory use
        def _calculate_attn(_q, _k, _v):
            attn = torch.matmul(_q, _k)
            attn = F.softmax(attn, dim=-1)
            _out = torch.matmul(attn, _v)
            return _out

        # 应用注意力
        out = checkpoint(_calculate_attn, q, k, v)  # [b, heads, h*w, head_dim]
        out2 = checkpoint(_calculate_attn, q2, k, v)
        out = out.permute(0, 1, 3, 2).contiguous().view(b, self.channels, h, w)  # [b, c, h, w]
        out2 = out2.permute(0, 1, 3, 2).contiguous().view(b, self.channels, h, w)

        if self.enable_rank:
            out = self.out_proj_out(out)
            out2 = self.out_proj_out2(out2)
        return self.to_out(out) + self.to_out2(out2)


class DefusionCrossAttentionLayer(nn.Module):

    def __init__(self, num, channels, num_heads=4, dropout=0.1, enable_rank=False, rank_ratio=4):
        super().__init__()
        self.num = num
        self.drop = nn.Dropout(dropout)
        self.CA_layers = nn.ModuleList(
            [DefuseCrossAttention(channels, num_heads, dropout, enable_rank, rank_ratio) for i in range(num)]
        )

    def forward(self, fuse1, fuse2, x):
        for i in range(self.num):
            x = self.CA_layers[i](fuse1, fuse2, x)
            x = self.drop(x)

        return x
