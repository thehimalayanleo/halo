"""Check each independently selectable precision and the trainable rank-16 path."""

import torch

from halo.kernels import inkling2_scaled as sc
from halo.kernels.inkling2_lora import InklingLoRA
from tests.common.harness import gpu_test_main, record_check


def test_projection():
    old = sc._FORWARD, sc._BACK
    try:
        _check_projection()
    finally:
        sc._FORWARD, sc._BACK = old


def _check_projection():
    torch.manual_seed(50)
    device = torch.cuda.get_device_capability()

    def sample(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    for n in (1024, 1152, 2304, 3072, 4096, 6144, 8192):
        x = sample(1024, n + 16)[:, :n]
        x[::31] = 0
        q, s = sc.encode(x)
        ref = x.float().abs().amax(1, keepdim=True).clamp_min(1e-20) / 448
        torch.testing.assert_close(s, ref, rtol=2e-6, atol=0)
        assert torch.isfinite(q.float()).all() and torch.count_nonzero(q[::31].float()) == 0
        assert (q.float() * s - x).norm() / x.float().norm() < 0.03
    for m, n, k in [(1024, 3072, 2304), (2048, 1024, 2304), (4096, 2304, 3072)]:
        x = sample(m, k).requires_grad_()
        w = sample(n, k) / k**0.5
        a = (sample(16, k) / k**0.5).requires_grad_()
        b = (sample(n, 16) * 0.01).requires_grad_()
        d = sample(m, n)

        def measure():
            out = InklingLoRA.apply(x, w, a, b, 2.0)
            return (out.detach(), *torch.autograd.grad(out, (x, a, b), d))

        sc._BACK = sc._FORWARD = False
        original = measure()
        for sc._FORWARD, sc._BACK in [(False, True), (True, False), (True, True)]:
            new = measure()
            for j, (u, v) in enumerate(zip(new, original, strict=True)):
                if (j == 0 and sc._FORWARD or j == 1 and sc._BACK) and device == (9, 0):
                    assert (u.float() - v).norm() / v.float().norm() < 0.05
                else:
                    assert torch.equal(u, v)
        if device == (9, 0):
            w.zero_()
            assert sc.project(d, w, backward=True).count_nonzero() == 0
            assert sc.project(x, w, backward=False).count_nonzero() == 0


@gpu_test_main(exact_world_size=1, prefix="inkling2_scaled", partial_state=False)
def run(ctx):
    checks = {}
    record_check(checks, "projection", test_projection)
    return {"checks": checks}


if __name__ == "__main__":
    run()
