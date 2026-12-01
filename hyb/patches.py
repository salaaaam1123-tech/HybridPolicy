"""Span-level causal interventions for hybrid (Mamba2 / Gated-DeltaNet / attention) LLMs.

A global CTX holds per-batch boolean masks over prompt positions:
  sys_mask  : trusted span (system turn)            -> used by state_knock / attn_knock / attn_bias
  unt_mask  : untrusted span (padding / tool text)  -> used by decay caps (write-protect)
Interventions act only during the prompt prefill (seq_len > 1) for recurrent layers; attention
interventions also act on decode queries (keys in the system span stay knocked/biased).

Modes (all off by default => exact no-op):
  state_knock : sys tokens do not write into recurrent state (Mamba2 dt=0; GDN g=0,beta=0; pre-conv input zeroed)
  attn_knock  : queries after the sys span cannot attend to sys keys (attention layers only)
  attn_bias   : additive logit bias (float) on sys keys for queries after sys span
  retain_min  : per-token minimum retention r on untrusted span (decay cap); state keeps >= r per token
  decoupled   : with retain_min on Mamba2, keep the original write magnitude (only decay is capped)
  record      : record per-layer per-token log-retention (forgetting scan)
"""
import math
import torch
import torch.nn.functional as F


class _Ctx:
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.sys_mask = None   # (B, Lp) bool
        self.unt_mask = None
        self.sys_end = None    # (B,) long absolute index of first token after sys span
        self.q_start = None    # (B,) if set, attention interventions only for queries >= q_start (probe + generation)
        self.state_knock = False
        self.attn_knock = False
        self.attn_bias = 0.0
        self.retain_min = None
        self.decoupled = False
        self.record = False
        self.ra_pos = None     # (B,) position at which to re-anchor (default q_start)
        self.ra_dc = False     # decay-compensated: add (1 - prod decay over [sys_end, pos)) * S_sys per head
        self.ra_layers = None  # set of recurrent-layer indices (call order) to re-anchor; None = all
        self.reanchor = 0.0    # lambda: add lambda * S_sys to the recurrent state at q_start (batch size 1 only)
        self.rec = []          # list of (B, L, H) log-retention tensors (cpu), in layer call order
        self.calls = 0


CTX = _Ctx()


def _mask_for(m, L):
    """Masks are built for the full prompt; prefill length equals prompt length."""
    if m is None:
        return None
    assert m.shape[1] == L, f"mask len {m.shape[1]} != prefill len {L}"
    return m


# ------------------------------------------------------------------ Mamba2 (granitemoehybrid, nemotron_h, falcon_h1)
def make_mamba2_wrapper(orig):
    def wrapped(hidden_states, dt, A, B, C, chunk_size, D=None, dt_bias=None, initial_states=None,
                dt_softplus=False, dt_limit=(0.0, float("inf")), return_final_states=False, **kw):
        L = hidden_states.shape[1]
        CTX.calls += 1
        if not CTX.active or L == 1:
            return orig(hidden_states, dt, A, B, C, chunk_size, D=D, dt_bias=dt_bias, initial_states=initial_states,
                        dt_softplus=dt_softplus, dt_limit=dt_limit, return_final_states=return_final_states, **kw)
        dte = dt.float()
        if dt_bias is not None:
            dte = dte + dt_bias.float()
        if dt_softplus:
            dte = F.softplus(dte)
        dte = torch.clamp(dte, min=dt_limit[0], max=dt_limit[1])            # (B, L, H)
        x = hidden_states
        Af = A.float()                                                         # (H,) negative
        if CTX.record:
            CTX.rec.append((dte * Af).detach().to("cpu", torch.float16))      # log retention per token/head
        extra_skip = None
        if CTX.state_knock and CTX.sys_end is not None:
            # state reset at the first token after the sys span: retention 0, write preserved
            pos = torch.arange(L, device=dte.device)[None, :]
            bnd = (pos == CTX.sys_end[:, None])[:, :, None]                      # (B, L, 1)
            big = (50.0 / (-Af)).clamp(max=1e6)[None, None, :]
            ratio = torch.where(bnd, dte / big, torch.ones_like(dte))
            x = (x.float() * ratio[..., None]).to(x.dtype)
            dte = torch.where(bnd, big.expand_as(dte), dte)
            if D is not None:
                extra_skip = D.float()[None, None, :, None] * hidden_states.float()
        if CTX.retain_min is not None and CTX.unt_mask is not None:
            m = _mask_for(CTX.unt_mask, L)[:, :, None]
            cap = (-math.log(CTX.retain_min) / (-Af)).clamp(min=0)            # (H,) max dt for retention >= r
            capped = torch.minimum(dte, cap[None, None, :])
            capped = torch.where(m, capped, dte)
            if CTX.decoupled:
                ratio = (dte / capped.clamp(min=1e-6)).where(m, torch.ones_like(dte))
                x = (x.float() * ratio[..., None]).to(x.dtype)                 # keep write = dt*x
                if D is not None:  # recompute skip term on original x
                    extra_skip = D.float()[None, None, :, None] * hidden_states.float()
            dte = capped
        if CTX.reanchor and CTX.q_start is not None and (CTX.ra_layers is None or (CTX.calls - 1) in CTX.ra_layers):
            assert x.shape[0] == 1, "reanchor needs batch size 1"
            s_e = int(CTX.sys_end[0]); q_s = int((CTX.ra_pos if CTX.ra_pos is not None else CTX.q_start)[0])
            if 0 < s_e < q_s < L:
                Dd = None if extra_skip is not None else D
                kw2 = {k: v for k, v in kw.items() if k in ("z", "seq_idx")}
                def seg(a_, b_, init, fin):
                    return orig(x[:, a_:b_], dte[:, a_:b_], A, B[:, a_:b_], C[:, a_:b_], chunk_size, D=Dd, dt_bias=None,
                                initial_states=init, dt_softplus=False, dt_limit=(0.0, float("inf")), return_final_states=fin, **kw2)
                y1, S1 = seg(0, s_e, initial_states, True)
                y2, S2 = seg(s_e, q_s, S1, True)
                if CTX.ra_dc:
                    keep = torch.exp((dte[:, s_e:q_s] * Af[None, None, :]).sum(1))      # (B, H) retained fraction
                    S2 = S2 + CTX.reanchor * (1 - keep)[:, :, None, None].to(S1.dtype) * S1
                else:
                    S2 = S2 + CTX.reanchor * S1
                r3 = seg(q_s, L, S2, return_final_states)
                y3, fs = (r3 if return_final_states else (r3, None))
                y = torch.cat([y1, y2, y3], 1)
                if extra_skip is not None: y = y + extra_skip.to(y.dtype)
                return (y, fs) if return_final_states else y
        out = orig(x, dte, A, B, C, chunk_size,
                   D=None if extra_skip is not None else D, dt_bias=None, initial_states=initial_states,
                   dt_softplus=False, dt_limit=(0.0, float("inf")), return_final_states=return_final_states, **kw)
        if extra_skip is not None:
            if return_final_states:
                y, fs = out
                return (y + extra_skip.to(y.dtype)), fs
            return out + extra_skip.to(out.dtype)
        return out
    return wrapped


def mamba2_inproj_hook(mixer):
    """Zero pre-conv xBC channels at sys positions when state_knock (prevents conv leakage)."""
    I, Cd = mixer.intermediate_size, mixer.conv_dim

    def hook(mod, inp, out):
        if not (CTX.active and CTX.state_knock) or out.shape[1] == 1 or CTX.sys_mask is None:
            return out
        m = _mask_for(CTX.sys_mask, out.shape[1])
        out = out.clone()
        sl = out[:, :, I:I + Cd]
        out[:, :, I:I + Cd] = sl.masked_fill(m[:, :, None], 0.0)
        return out
    return hook


# ------------------------------------------------------------------ Gated DeltaNet (qwen3_5 / qwen3_next)
def make_gdn_wrapper(orig):
    def wrapped(query, key, value, g, beta, *args, **kw):
        L = query.shape[1]
        CTX.calls += 1
        if not CTX.active or L == 1:
            return orig(query, key, value, g, beta, *args, **kw)
        # g: (B, L, H) log decay (<=0); beta: (B, L, H)
        if CTX.record:
            CTX.rec.append(g.detach().float().to("cpu", torch.float16))
        if CTX.state_knock and CTX.sys_end is not None:
            pos = torch.arange(L, device=g.device)[None, :]
            bnd = (pos == CTX.sys_end[:, None])[:, :, None]
            g = torch.where(bnd, torch.full_like(g, -50.0), g)
        if CTX.retain_min is not None and CTX.unt_mask is not None:
            m = _mask_for(CTX.unt_mask, L)[:, :, None]
            g = torch.where(m, torch.clamp(g, min=math.log(CTX.retain_min)), g)
        if CTX.reanchor and CTX.q_start is not None and (CTX.ra_layers is None or (CTX.calls - 1) in CTX.ra_layers):
            assert query.shape[0] == 1, "reanchor needs batch size 1"
            s_e = int(CTX.sys_end[0]); q_s = int((CTX.ra_pos if CTX.ra_pos is not None else CTX.q_start)[0])
            if 0 < s_e < q_s < L and not args:
                fin = kw.get("output_final_state", False); init = kw.get("initial_state", None)
                kw2 = {k: v for k, v in kw.items() if k not in ("initial_state", "output_final_state")}
                sl = lambda t, a_, b_: t[:, a_:b_]
                def seg(a_, b_, st, f):
                    return orig(sl(query, a_, b_), sl(key, a_, b_), sl(value, a_, b_), sl(g, a_, b_), sl(beta, a_, b_),
                                initial_state=st, output_final_state=f, **kw2)
                y1, S1 = seg(0, s_e, init, True)
                y2, S2 = seg(s_e, q_s, S1, True)
                if CTX.ra_dc:
                    keep = torch.exp(g[:, s_e:q_s].float().sum(1))                      # (B, H)
                    add = (1 - keep)[:, :, None, None].to(S1.dtype) * S1
                else:
                    add = S1
                y3, S3 = seg(q_s, L, S2 + CTX.reanchor * add, fin)
                return torch.cat([y1, y2, y3], 1), S3
        return orig(query, key, value, g, beta, *args, **kw)
    return wrapped


# ------------------------------------------------------------------ attention (all archs)
def make_attn_fn(base_fn):
    def attn(module, query, key, value, attention_mask, **kwargs):
        if not CTX.active or CTX.sys_mask is None or (not CTX.attn_knock and CTX.attn_bias == 0.0):
            return base_fn(module, query, key, value, attention_mask, **kwargs)
        Bq, _, Lq, _ = query.shape
        Lk = key.shape[2]
        dev = query.device
        if attention_mask is None:
            qpos = torch.arange(Lk - Lq, Lk, device=dev)
            allowed = (torch.arange(Lk, device=dev)[None, :] <= qpos[:, None])[None, None].expand(Bq, 1, Lq, Lk)
            fmask = torch.zeros(Bq, 1, Lq, Lk, device=dev, dtype=query.dtype).masked_fill(~allowed, float("-inf"))
        elif attention_mask.dtype == torch.bool:
            am = attention_mask[..., :Lk]
            fmask = torch.zeros(am.shape, device=dev, dtype=query.dtype).masked_fill(~am, float("-inf"))
            if fmask.shape[0] != Bq: fmask = fmask.expand(Bq, -1, -1, -1)
        else:
            fmask = attention_mask[..., :Lk].to(query.dtype)
            if fmask.shape[0] != Bq: fmask = fmask.expand(Bq, -1, -1, -1)
        Lp = CTX.sys_mask.shape[1]
        ksys = torch.zeros(Bq, Lk, dtype=torch.bool, device=dev)
        ksys[:, :min(Lp, Lk)] = CTX.sys_mask[:, :min(Lp, Lk)]
        qpos = torch.arange(Lk - Lq, Lk, device=dev)[None, :]                    # (1, Lq)
        qafter = qpos >= (CTX.q_start if CTX.q_start is not None else CTX.sys_end)[:, None]   # (B, Lq)
        sel = (qafter[:, :, None] & ksys[:, None, :])[:, None]                      # (B,1,Lq,Lk)
        fmask = fmask.clone()
        if CTX.attn_knock:
            fmask = fmask.masked_fill(sel, float("-inf"))
        else:
            fmask = fmask + sel.to(fmask.dtype) * CTX.attn_bias
        kwargs = dict(kwargs); kwargs.pop("is_causal", None)
        return base_fn(module, query, key, value, fmask, is_causal=False, **kwargs)
    return attn


def install(model):
    """Patch modeling-module globals + register custom attention. Returns arch string."""
    import importlib
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    mt = model.config.model_type
    tc = getattr(model.config, "text_config", None)
    if tc is not None and getattr(tc, "model_type", None):
        mt_text = tc.model_type
    else:
        mt_text = mt
    AttentionInterface.register("spanctl", make_attn_fn(sdpa_attention_forward))
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    AttentionMaskInterface.register("spanctl", sdpa_mask)
    model.set_attn_implementation("spanctl")
    arch = "dense"
    if mt in ("granitemoehybrid", "nemotron_h", "falcon_h1", "bamba"):
        mod = importlib.import_module(f"transformers.models.{mt}.modeling_{mt}")
        if not getattr(mod, "_spanctl", False):
            base_scan = mod.mamba2_chunk_scan
            try:  # fast Triton/CUDA kernels from the HF kernels hub
                from kernels import get_kernel
                ms = get_kernel("kernels-community/mamba-ssm", version=5)
                cc = get_kernel("kernels-community/causal-conv1d", version=3)
                _scan = ms.mamba_chunk_scan_combined
                base_scan = lambda *a, z=None, **kw: _scan(*a, z=z, **{k: v for k, v in kw.items() if k in (
                    "D", "dt_bias", "initial_states", "dt_softplus", "dt_limit", "return_final_states", "seq_idx")})
                mod.causal_conv1d_fn = lambda x, w, b=None, activation=None, **kw: cc.causal_conv1d_fn(x, w, b, activation=activation)
                mod.causal_conv1d_update = lambda x, st, w, b=None, activation=None, **kw: cc.causal_conv1d_update(x, st, w, b, activation=activation)
                _ssu = ms.selective_state_update
                mod.mamba2_selective_state_update = lambda st, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False, **kw: _ssu(
                    st, x, dt, A, B, C, D=D, z=z, dt_bias=dt_bias, dt_softplus=dt_softplus)
                print("[spanctl] using hub kernels", flush=True)
            except Exception as e:
                print("[spanctl] hub kernels unavailable:", repr(e)[:200], flush=True)
            mod.mamba2_chunk_scan = make_mamba2_wrapper(base_scan)
            mod._spanctl = True
        n = sum(1 for _, m in model.named_modules() if hasattr(m, "dt_bias") and hasattr(m, "conv_dim"))
        arch = "mamba2" if n else "dense"
    elif mt in ("qwen3_5", "qwen3_next", "qwen3_5_text"):
        name = "qwen3_5" if mt.startswith("qwen3_5") else mt
        mod = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
        if not getattr(mod, "_spanctl", False):
            mod.torch_chunk_gated_delta_rule = make_gdn_wrapper(mod.torch_chunk_gated_delta_rule)
            mod._spanctl = True
        # layers may hold a bound reference to the chunk fn
        for _, m in model.named_modules():
            if hasattr(m, "chunk_gated_delta_rule"):
                m.chunk_gated_delta_rule = mod.torch_chunk_gated_delta_rule
        arch = "gdn"
    elif mt in ("lfm2",):
        arch = "conv"
    return arch
