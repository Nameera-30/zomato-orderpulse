import torch

from orderpulse.features.prepare import CAT_COLS
from orderpulse.models.network import OrderPulseNet

CARD = {c: 50 for c in CAT_COLS}
N_DENSE = 20


def _batch(b: int = 32) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        "cat": torch.randint(1, 50, (b, len(CAT_COLS)), generator=g),
        "dense": torch.randn(b, N_DENSE, generator=g),
        "text": torch.randn(b, 384, generator=g),
    }


def test_output_shapes() -> None:
    delay, logit = OrderPulseNet(CARD, N_DENSE)(_batch())
    assert delay.shape == (32,) and logit.shape == (32,)


def test_unknown_ids_do_not_crash() -> None:
    batch = _batch()
    batch["cat"][:] = 0
    delay, logit = OrderPulseNet(CARD, N_DENSE).eval()(batch)
    assert torch.isfinite(delay).all() and torch.isfinite(logit).all()


def test_one_batch_overfit() -> None:
    torch.manual_seed(0)
    batch = _batch()
    y_reg = torch.randn(32) * 5
    y_cls = (torch.rand(32) > 0.5).float()
    model = OrderPulseNet(CARD, N_DENSE, dropout1=0.0, dropout2=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    reg_loss, cls_loss = torch.nn.HuberLoss(delta=5.0), torch.nn.BCEWithLogitsLoss()
    first = None
    for _ in range(400):
        opt.zero_grad()
        delay, logit = model(batch)
        loss = reg_loss(delay, y_reg) + cls_loss(logit, y_cls)
        loss.backward()
        opt.step()
        if first is None:
            first = loss.item()
    assert first is not None and loss.item() < 0.1 * first