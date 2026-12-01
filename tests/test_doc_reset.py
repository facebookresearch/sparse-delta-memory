# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Document reset: sdm_write_read(..., cu_seqlens=, init_memory=) and SparseDeltaMemory.forward(..., cu_seqlens=)."""
import pytest
import torch

from sdm_testlib import bits_equal, layer_fwd_bwd, layer_inputs, make_layer, make_op_inputs, rel_max

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

W = R = 64
HD = 128
C = 64
SPH = 512                      # few slots per stream: many collisions inside and across documents
GRADS = ("init", "k_val", "v", "beta", "g", "q_val")


def _modern():
    from sparse_delta_memory.cuda import _device
    return torch.cuda.is_available() and _device.backend(torch.device("cuda")) == "modern"


def _inputs(P, T, dtype, seed=0, kwd=False):
    d = make_op_inputs(P, T, W, R, HD, SPH, dtype, seed=seed)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    if kwd:   # key-weighted decay: one gate per write
        d["g"] = (-torch.rand(P, T, W, device="cuda", generator=gen) * 0.5).to(dtype)
    d["init"] = (torch.randn(SPH, HD, device="cuda", generator=gen) * 0.1).to(dtype)
    d["cot"] = torch.randn(P * T, HD, device="cuda", generator=gen).to(dtype)
    return d


def _run(d, cu_seqlens=None, streams=None, tokens=None):
    """Op forward + backward from memory = expand_memory_batch(init, P') on streams[:] x tokens[s:e] (default: all);
    returns readings [P' * T', HD] and the grads of init and of the token inputs."""
    from sparse_delta_memory.memory_ops import expand_memory_batch, sdm_write_read
    streams = streams if streams is not None else slice(0, d["k_idx"].shape[0])
    tokens = tokens if tokens is not None else slice(None)
    k_idx = d["k_idx"][streams, tokens] - streams.start * SPH     # stream-local slot ranges from 0
    q_idx = d["q_idx"][streams, tokens] - streams.start * SPH
    P, T = k_idx.shape[:2]
    leaves = {"init": d["init"].detach().clone().requires_grad_(True)}
    for n in GRADS[1:]:
        leaves[n] = d[n][streams, tokens].detach().clone().requires_grad_(True)
    memory = expand_memory_batch(leaves["init"], P)
    kw = {} if cu_seqlens is None else dict(cu_seqlens=cu_seqlens, init_memory=leaves["init"].detach())
    y = sdm_write_read(memory, k_idx, leaves["k_val"], leaves["v"], leaves["beta"], leaves["g"], q_idx,
                       leaves["q_val"], chunk_size=C, num_memory_slots=SPH, num_parallel=P, **kw)
    cot = d["cot"].view(d["k_idx"].shape[0], d["k_idx"].shape[1], HD)[streams, tokens].reshape(P * T, HD)
    grads = torch.autograd.grad(y, [leaves[n] for n in GRADS], grad_outputs=cot)
    return y.detach(), dict(zip(GRADS, grads))


def _replay(d, lens, dtype=None):
    """Independent reference: every document of every stream through the canonical op alone, from init (optionally
    in another dtype); readings and token grads in place, init grads summed over all documents."""
    dd = {k: (v.to(dtype) if dtype is not None and v.is_floating_point() else v) for k, v in d.items()}
    P, T = d["k_idx"].shape[:2]
    y = torch.empty(P, T, HD, device="cuda", dtype=dd["init"].dtype)
    grads = {n: torch.zeros_like(dd[n]) for n in GRADS}
    for p, row in enumerate(lens):
        s = 0
        for n_tok in row:
            yp, gp = _run(dd, streams=slice(p, p + 1), tokens=slice(s, s + n_tok))
            y[p, s:s + n_tok] = yp.view(n_tok, HD)
            grads["init"] += gp["init"]
            for n in GRADS[1:]:
                grads[n][p, s:s + n_tok] = gp[n][0]
            s += n_tok
    return y.view(P * T, HD), grads


def _cu(lens, device="cuda"):
    """cu_seqlens over the flattened streams (FlashAttention / FLA offsets) from per-stream document lengths."""
    flat = [n for row in lens for n in row]
    return torch.tensor([0] + flat, dtype=torch.int32).cumsum(0).to(torch.int32).to(device)


def _layer_replay(kwd):
    """The layer with boundaries (2 heads; documents of each row restart from the learned bank, per head) against every
    document run alone through the same layer: output, input gradient and every parameter gradient (1e-5: the
    projections run at other row counts)."""
    layer = make_layer(dtype=torch.float32, num_writes=W, num_reads=R, key_weighted_decay=kwd)
    with torch.no_grad():
        layer.memory.normal_(0, 0.3)
    lens = [[100, 1, 90, 65], [37, 219]]
    x, gy = layer_inputs(2, 256, 256, dtype=torch.float32)
    xi = x.detach().clone().requires_grad_(True)
    y, cache = layer(xi, cu_seqlens=_cu(lens))
    assert cache is None
    y.backward(gy)
    got = {"out": y.detach(), "grad_x": xi.grad, **{n: p.grad.clone() for n, p in layer.named_parameters()}}
    xr = x.detach().clone().requires_grad_(True)
    layer.zero_grad(set_to_none=True)
    rows = []
    for b, row in enumerate(lens):
        s, outs = 0, []
        for n in row:
            outs.append(layer(xr[b:b + 1, s:s + n])[0])
            s += n
        rows.append(torch.cat(outs, 1))
    ref_y = torch.cat(rows, 0)
    ref_y.backward(gy)
    ref = {"out": ref_y.detach(), "grad_x": xr.grad, **{n: p.grad for n, p in layer.named_parameters()}}
    for n in ref:
        assert rel_max(ref[n], got[n]) <= 1e-5, n


def _assert_bitwise(a, b):
    ya, ga = a
    yb, gb = b
    assert bits_equal(ya, yb), "readings"
    for n in GRADS:
        assert bits_equal(ga[n], gb[n]), n


@pytest.mark.skipif(not _modern(), reason="document reset needs an sm_90+ GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_single_document_is_bitwise_canonical(dtype, ieee_fp32):
    """One document per stream gives the op's bits (forward and backward, the initial memory's gradient included),
    from device and host cu_seqlens alike; same for the layer."""
    P, T = 4, 320
    d = _inputs(P, T, dtype)
    canon = _run(d)
    _assert_bitwise(canon, _run(d, cu_seqlens=torch.arange(P + 1, device="cuda", dtype=torch.int32) * T))
    _assert_bitwise(canon, _run(d, cu_seqlens=torch.arange(P + 1, dtype=torch.int64) * T))

    layer = make_layer(dtype=dtype, num_writes=W, num_reads=R)
    x, gy = layer_inputs(2, 256, 256, dtype=dtype)
    ref = layer_fwd_bwd(layer, x, gy)
    xi = x.detach().clone().requires_grad_(True)
    y, cache = layer(xi, cu_seqlens=_cu([[256], [256]]))
    assert cache is None
    y.backward(gy)
    got = {"out": y.detach(), "grad_x": xi.grad, **{"grad." + n: p.grad for n, p in layer.named_parameters()}}
    assert ref.keys() == got.keys() and all(bits_equal(ref[n], got[n]) for n in ref), \
        [n for n in ref if not bits_equal(ref[n], got[n])]


@pytest.mark.skipif(not _modern(), reason="document reset needs an sm_90+ GPU")
@pytest.mark.parametrize("dtype,kwd", [(torch.float32, False), (torch.bfloat16, False), (torch.float32, True)])
def test_documents_match_per_document_replay(dtype, kwd, ieee_fp32, monkeypatch):
    """Several documents per stream (chunk-aligned and mid-chunk boundaries, 1-token documents, a one-document
    stream) against every document run alone through the canonical op: no cross-document bleed; float32 within 1e-6
    (initial-memory gradient included), bfloat16 within the per-document bfloat16 reference's own error; bitwise
    run to run, and the no-grad forward (one step per slab) gives the training readings' bits. In float32, the layer
    (2 heads, 2 rows) against every document run alone through the same layer."""
    from sparse_delta_memory import memory_ops
    T = 320
    lens = [[64, 37, 1, 90, 128], [1, 1, 1, 317], [320], [100, 63, 1, 155, 1]]
    d = _inputs(len(lens), T, dtype, seed=5, kwd=kwd)
    cu_seqlens = _cu(lens)
    got = _run(d, cu_seqlens=cu_seqlens)
    _assert_bitwise(got, _run(d, cu_seqlens=cu_seqlens.cpu().long()))   # run to run, from int64 host offsets
    monkeypatch.setattr(memory_ops, "SLAB_CHUNKS_PER_SM", 0)
    monkeypatch.setattr(memory_ops, "SLAB_BYTES", 1)
    with torch.no_grad():
        memory = memory_ops.expand_memory_batch(d["init"], len(lens))
        y = memory_ops.sdm_write_read(memory, d["k_idx"], d["k_val"], d["v"], d["beta"], d["g"], d["q_idx"],
                                      d["q_val"], chunk_size=C, num_memory_slots=SPH, num_parallel=len(lens),
                                      cu_seqlens=cu_seqlens, init_memory=d["init"])
    assert memory_ops.last_dispatch()["slab_steps"] == 1
    assert bits_equal(got[0], y)
    if dtype == torch.float32:
        _layer_replay(kwd)
        ref = _replay(d, lens)
        assert rel_max(ref[0], got[0]) <= 1e-6, "readings"
        for n in GRADS:
            assert rel_max(ref[1][n], got[1][n]) <= 1e-6, n
    else:
        ref32 = _replay(d, lens, torch.float32)
        ref16 = _replay(d, lens)
        for name, a, b, r in [("readings", got[0], ref16[0], ref32[0])] + \
                [(n, got[1][n], ref16[1][n], ref32[1][n]) for n in GRADS]:
            assert rel_max(r, a.float()) <= 2 * rel_max(r, b.float()) + 1e-3, name


@pytest.mark.skipif(not _modern(), reason="document reset needs an sm_90+ GPU")
def test_edge_cases_and_refusals(ieee_fp32):
    """Every token its own document, and a boundary at the last token, match the per-document replay (one stream);
    invalid cu_seqlens and malformed or unsupported calls are refused before any work."""
    from sparse_delta_memory.memory_ops import UnsupportedConfigurationError, _DocStarts, _doc_starts, sdm_write_read
    T = 130
    for lens in ([[1] * T], [[129, 1]]):
        d = _inputs(1, T, torch.float32, seed=7)
        got = _run(d, cu_seqlens=_cu(lens))
        ref = _replay(d, lens)
        assert rel_max(ref[0], got[0]) <= 1e-6
        for n in GRADS:
            assert rel_max(ref[1][n], got[1][n]) <= 1e-6, n

    P = 2
    d = _inputs(P, T, torch.float32, seed=7)
    args = [d["init"].repeat(P, 1), d["k_idx"], d["k_val"], d["v"], d["beta"], d["g"], d["q_idx"], d["q_val"]]
    kw = dict(chunk_size=C, num_memory_slots=SPH, num_parallel=P)
    cu = _cu([[T], [T]])
    bad_cu = [cu.float(), cu.view(1, -1), cu + 1, cu - (cu == 2 * T).int(),
              _cu([[0, T], [T]]),                         # an empty document
              _cu([[100], [2 * T - 100]]),                # a document across the stream boundary
              _cu([[100], [2 * T - 100]], device="cpu"),  # the same, checked on the host
              _DocStarts(cu, P, T)]                       # the layer's private map: not accepted by the op
    for c, err in zip(bad_cu, [TypeError] + [ValueError] * 6 + [TypeError]):
        with pytest.raises(err, match="cu_seqlens"):
            sdm_write_read(*args, **kw, cu_seqlens=c, init_memory=d["init"])
    assert bits_equal(_doc_starts(cu, P, T, "cuda").seg, _doc_starts(cu.cpu(), P, T, cu.device).seg)   # device names
    for bad in [dict(cu_seqlens=cu), dict(init_memory=d["init"]),
                dict(cu_seqlens=cu, init_memory=d["init"].double()),
                dict(cu_seqlens=cu, init_memory=args[0])]:              # init_memory overlapping memory
        with pytest.raises(ValueError):
            sdm_write_read(*args, **kw, **bad)
    d16 = make_op_inputs(P, T, 16, 16, HD, SPH, torch.float32)
    with pytest.raises(UnsupportedConfigurationError):
        sdm_write_read(*[d16[n] for n in ("memory", "k_idx", "k_val", "v", "beta", "g", "q_idx", "q_val")], **kw,
                       cu_seqlens=cu, init_memory=d["init"])
    layer = make_layer(dtype=torch.float32, num_writes=W, num_reads=R)
    x, _ = layer_inputs(1, 64, 256, dtype=torch.float32)
    cache = layer.create_kv_cache(bsz=1, seq_len=0, dtype=torch.float32, device="cuda")
    with torch.no_grad(), pytest.raises(UnsupportedConfigurationError):
        layer(x, cache=cache, cu_seqlens=_cu([[64]]))
