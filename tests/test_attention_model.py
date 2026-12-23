"""AttentionModel 解码行为与 REINFORCE 反向传播单元测试。"""

import torch

from nets import AttentionModel


def test_attention_model_greedy_and_sampling() -> None:
    """验证贪心解码的确定性、采样解码的输出合法性及各张量维度。"""
    torch.manual_seed(0)
    model = AttentionModel(embedding_dim=64, n_encode_layers=2, n_heads=4)
    model.eval()
    x = torch.rand(4, 20, 2)

    # 1. 贪心解码应具有确定性
    model.set_decode_type("greedy")
    with torch.no_grad():
        cost1, ll1, pi1 = model(x, return_pi=True)
        cost2, ll2, pi2 = model(x, return_pi=True)
    assert torch.equal(pi1, pi2)
    assert torch.allclose(cost1, cost2)
    assert pi1.shape == (4, 20)
    assert (ll1 < 0).all()

    # 2. 采样解码应返回合法路径与正的路径长度
    model.set_decode_type("sampling")
    with torch.no_grad():
        cost_s, ll_s, pi_s = model(x, return_pi=True)
    assert cost_s.shape == (4,)
    assert ll_s.shape == (4,)
    assert pi_s.shape == (4, 20)
    assert (cost_s > 0).all()


def test_attention_model_reinforce_backward() -> None:
    """验证 REINFORCE 策略梯度损失能将有限非空梯度回传至模型全部参数。"""
    model = AttentionModel(embedding_dim=64, n_encode_layers=2, n_heads=4)
    model.set_decode_type("sampling")
    x = torch.rand(4, 20, 2)

    cost, ll = model(x)
    # 模拟 REINFORCE 策略梯度损失：对 advantage 做 detach，仅通过 ll 反传梯度
    advantage = (cost - cost.mean()).detach()
    loss = (advantage * ll).mean()
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"参数 {name} 没有收到梯度"
        assert torch.isfinite(param.grad).all(), f"参数 {name} 的梯度包含 NaN 或 Inf"