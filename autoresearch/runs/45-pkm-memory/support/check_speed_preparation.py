"""Disposable CPU algebra checks for prepared sparse-gradient and fused AdamW paths."""
from __future__ import annotations
import json
from pathlib import Path
import torch

RUN = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(2)
    gen = torch.Generator().manual_seed(42)
    maximum = 0.0
    for mode in ('same', 'repeated', 'mixed', 'cancellation'):
        ids = torch.randint(0, 256, (512,), generator=gen)
        if mode == 'same': ids.fill_(7)
        if mode == 'repeated': ids %= 11
        source = torch.randn(512, 16, generator=gen)
        if mode == 'cancellation':
            ids.fill_(7); source[::2].fill_(1.0 + 2**-17); source[1::2].fill_(-1.0)
        reference = torch.zeros(256, 16).index_add_(0, ids, source)
        actual = torch.zeros_like(reference)
        for start in range(0, 512, 128):
            selected = ids[start:start+128]
            same = (selected[:, None] == selected[None, :]).float()
            first = torch.tril(same, diagonal=-1).sum(-1) == 0
            grouped = same.t() @ source[start:start+128]
            actual.index_add_(0, selected[first], grouped[first])
        error = (actual-reference).norm().item() / max(reference.norm().item(), 1e-30)
        maximum = max(maximum, error)
        assert error <= .03, (mode, error)
    # Independent torch.optim.AdamW against the public tile helper's algebra.
    initial = torch.randn(65536, generator=gen)*.01
    p = initial.clone(); m = torch.zeros_like(p); v = torch.zeros_like(p)
    independent = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.AdamW([independent], lr=.001, betas=(.8,.995), eps=1e-10, weight_decay=0.)
    for step, rate in enumerate((.05,.5,1.,.2),1):
        raw = torch.randn(p.shape,generator=gen)*.001 if step != 3 else torch.zeros_like(p)
        g=raw/64; m=.8*m+(1-.8)*g; v=.995*v+(1-.995)*g.square()
        p = p - (.001*rate/(1-.8**step))*m/(v.sqrt()/(1-.995**step)**.5+1e-10)
        independent.grad=g; optimizer.param_groups[0]['lr']=.001*rate; optimizer.step()
        assert torch.allclose(p,independent,atol=1e-6,rtol=1e-6)
    result={'passed':True,'scatter_matrix_matches_index_add':True,'scatter_max_relative_l2':maximum,
            'adamw_matches_independent_torch':True,'zero_gradient_moment_decay':True,
            'scope':'CPU algebra only; native instruction precision, aliasing and speed are unmeasured'}
    (RUN/'artifacts/speed-cpu-checks-01.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__': main()
