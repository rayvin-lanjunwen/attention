"""GraphAttentionEncoder 输出维度、排列对称性与梯度流单元测试。"""

import torch

from nets import GraphAttentionEncoder


def test_encoder_output_shapes_and_no_nan() -> None:
    """验证 BatchNorm/InstanceNorm 与不同输入模式下编码器输出形状及数值有限性。"""
    # 情况 1：直接输入原始二维坐标 (node_dim=2) + 默认 BatchNorm
    enc_raw = GraphAttentionEncoder(
        n_heads=8, embed_dim=128, n_layers=3, node_dim=2
    )
    x_raw = torch.rand(4, 20, 2)
    h_raw, g_raw = enc_raw(x_raw)
    assert h_raw.shape == (4, 20, 128)
    assert g_raw.shape == (4, 128)
    assert torch.isfinite(h_raw).all()
    assert torch.isfinite(g_raw).all()

    # 情况 2：输入外部投影好的特征 (node_dim=None) + InstanceNorm
    enc_embed = GraphAttentionEncoder(
        n_heads=8,
        embed_dim=128,
        n_layers=2,
        node_dim=None,
        normalization="instance",
    )
    x_embed = torch.randn(4, 20, 128)
    h_embed, g_embed = enc_embed(x_embed)
    assert h_embed.shape == (4, 20, 128)
    assert g_embed.shape == (4, 128)
    assert torch.isfinite(h_embed).all()
    assert torch.isfinite(g_embed).all()


def test_encoder_permutation_equivariance() -> None:
    """验证编码器对节点嵌入满足排列等变性、对整图嵌入满足排列不变性。"""
    torch.manual_seed(0)
    enc = GraphAttentionEncoder(
        n_heads=8, embed_dim=128, n_layers=3, node_dim=2
    )
    enc.eval()  # 评估模式：固定 BatchNorm 统计量

    x = torch.rand(2, 20, 2)
    perm = torch.randperm(20)
    x_perm = x[:, perm, :]  # 打乱城市顺序

    with torch.no_grad():
        h, g = enc(x)
        h_perm, g_perm = enc(x_perm)

    # 节点嵌入应随输入城市同步重排（排列等变性）
    assert torch.allclose(h_perm, h[:, perm, :], atol=1e-5)
    # 图嵌入应与城市输入顺序无关（排列不变性）
    assert torch.allclose(g_perm, g, atol=1e-5)


def test_encoder_backward_gradients() -> None:
    """验证编码器所有可训练参数均能获得有限非空梯度。"""
    enc = GraphAttentionEncoder(
        n_heads=8, embed_dim=128, n_layers=3, node_dim=2
    )
    x = torch.rand(4, 20, 2)
    h, g = enc(x)
    loss = h.sum() + g.sum()
    loss.backward()

    for name, param in enc.named_parameters():
        assert param.grad is not None, f"参数 {name} 没有收到梯度"
        assert torch.isfinite(param.grad).all(), f"参数 {name} 的梯度包含 NaN 或 Inf"