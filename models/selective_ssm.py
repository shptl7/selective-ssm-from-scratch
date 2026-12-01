import math

import torch
import torch.nn.functional as F
from torch import nn

from models.ssm_scan import parallel_scan, selective_scan

SCANS = ("fused", "triton", "chunked", "naive")


class SelectiveSSM(nn.Module):
    def __init__(self, d_model, d_state = 16, d_conv = 4, expand = 2,
                 dt_min = 1e-3, dt_max = 1e-1):
        """
        Args:
            d_model: Input dimension.
            d_state: Latent state dimension (N in literature).
            d_conv: Convolution kernel size (for short-term local context).
            expand: Expansion factor (usually 2, making internal dim = 2 * d_model).
            dt_min, dt_max: Range that softplus(dt_proj.bias) is initialized into.
                These set the memory horizons available at init: the slowest state
                channel decays as exp(-dt), so its horizon is ~1/dt tokens. The
                defaults span 10..1000 tokens, which is Mamba's setting and is
                marginal once the sequence is longer than ~1000 - lower dt_min to
                cover longer contexts.
        """
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        self.d_state = d_state
        self.d_conv = d_conv

        # How forward() runs the recurrence. All four compute the same thing:
        #   fused:   selective_scan, which keeps no (B, L, d_inner*d_state) tensor for backward
        #   triton:  the same op as Triton kernels (models/ssm_triton.py); CUDA, or CPU
        #            with TRITON_INTERPRET=1
        #   chunked: materialize bar_A and scan_x, then parallel_scan with recompute
        #   naive:   the same, with autograd through the doubling loop (O(L log L)
        #            memory); see experiments/benchmark.py --naive-scan
        # return_internals=True always takes the materialized path, since it returns h.
        self.scan = "fused"

        # Input projection
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)

        # Convolution for local context
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )

        self.activation = nn.SiLU()

        # SSM Parameters
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))

        # D - simple skip connection
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # A_log and D parameterize the recurrence itself, not a linear map;
        # decaying them toward zero pushes A toward -1 and D toward 0. Tagged so
        # the optimizer can exclude them from weight decay.
        self.A_log._no_weight_decay = True
        self.D._no_weight_decay = True

        # Selective projection
        # x_proj projects the hidden state to [Delta, B, C]
        # dt_rank is usually d_model / 16
        dt_rank = max(1, self.d_model // 16)

        self.x_proj = nn.Linear(self.d_inner, dt_rank + d_state * 2, bias = False)

        # Projects delta from dt_rank back to d_inner
        self.dt_proj = nn.Linear(dt_rank, self.d_inner, bias=True)

        dt_init_std = 2.0 ** -0.5 * dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)

        # Initialize dt_proj bias so softplus(bias) lands log-uniformly in
        # [dt_min, dt_max]. This is load-bearing for long context: the decay per
        # step is exp(dt * A) with A in [-d_state, -1], so a large dt collapses
        # the state within a couple of tokens. A constant bias of 1.0 gives
        # dt ~= 1.31, i.e. exp(-1.31) ~= 0.27 for the slowest channel - a memory
        # horizon under one token, and no gradient path to a distant needle.
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        # Inverse softplus: we want softplus(bias) == dt, so bias = log(exp(dt)-1).
        # Written as dt + log(-expm1(-dt)) because that stays accurate for small dt.
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        # Guard against a generic re-init pass clobbering the above.
        self.dt_proj.bias._no_reinit = True

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, u, return_internals = False):
        """
        Args:
            u: (Batch, Length, D_model)
        """
        L = u.shape[1]

        #Expand input
        xz = self.in_proj(u)
        x,z = xz.chunk(2, dim = -1)

        # Causal depthwise convolution: pad d_conv-1 on both sides, then keep
        # the first L positions so output t never sees input > t.
        x = x.transpose(1,2) # Rearrange to (B, d_inner, L)
        x = self.conv1d(x)[:,:,:L]
        x = x.transpose(1,2)
        x = self.activation(x)

        # Selection mechanism
        x_dbl = self.x_proj(x)

        # Split into delta and SSM parts
        dt, B_ssm, C_ssm = torch.split(x_dbl, [self.dt_proj.in_features, self.d_state, self.d_state], dim=-1)

        dt = F.softplus(self.dt_proj(dt))

        # Discretization
        # A_log is (d_inner, d_state) -> exp() gives positive A -> negate gives negative A (decay)
        A = -torch.exp(self.A_log.float())   

        if self.scan not in SCANS:
            raise ValueError(f"scan must be one of {SCANS}, got {self.scan!r}")
        if self.scan in ("fused", "triton") and not return_internals:
            if self.scan == "triton":
                from models.ssm_triton import selective_scan_triton as scan_fn
            else:
                scan_fn = selective_scan
            y = scan_fn(x, dt, A, B_ssm, C_ssm)
        else:
            y, h = self._materialized_scan(x, dt, A, B_ssm, C_ssm)

        # Add skip connection D * u
        y = y + x * self.D

        # Gating (Mamba style): multiply by SiLU of the "z" branch
        y = y * F.silu(z)

        # Output projection
        out = self.out_proj(y)

        if return_internals:
            return out, {
                "delta": dt,      # The "Gate" (B, L, D_inner)
                "state": h,       # The Memory (B, L, D_inner, D_state)
                "z": z            # The Output Gate
            }

        return out

    def _materialized_scan(self, x, dt, A, B_ssm, C_ssm):
        """The recurrence with bar_A, scan_x and h built at full size. Returns (y, h)."""
        B, L, _ = x.shape

        # Discretize A
        # We need to unsqueeze to match dimensions
        dt_bs = dt.unsqueeze(-1) # (B, L, d_inner, 1)
        A_bs = A.view(1, 1, self.d_inner, self.d_state) # (1, 1, d_inner, d_state)      

        # bar_A: Decay factor for the scan
        bar_A = torch.exp(dt_bs * A_bs) # (B, L, d_inner, d_state)

        # Discretize B: Delta * B
        # B_ssm is (B, L, d_state). We broadcast to d_inner.
        B_ssm_bs = B_ssm.unsqueeze(2) # (B, L, 1, d_state)
        
        # scan_x: The input to the scan (u * bar_B)
        # Input x is (B, L, d_inner). 
        x_bs = x.unsqueeze(-1) # (B, L, d_inner, 1) 

        scan_x = (dt_bs * B_ssm_bs) * x_bs #(B, L, d_inner, d_state)

        # Reshape to (Batch, Length, d_inner * d_state)
        bar_A_flat = bar_A.view(B, L, -1)
        scan_x_flat = scan_x.view(B, L, -1)
        
        h_flat = parallel_scan(bar_A_flat, scan_x_flat, recompute=self.scan != "naive")
        
        # Reshape back to (B, L, d_inner, d_state)
        h = h_flat.view(B, L, self.d_inner, self.d_state)

        # Compute Output (y = C*h)
        # C_ssm is (B, L, d_state)
        C_ssm_bs = C_ssm.unsqueeze(2) # (B, L, 1, d_state)
        
        # Project state to output: Sum over d_state dimension
        y = torch.sum(h * C_ssm_bs, dim=-1) # (B, L, d_inner)
        return y, h

    def allocate_inference_cache(self, batch_size, device=None, dtype=None):
        """Zero-initialized (h, conv_state) for recurrent decoding.

        h:          (B, d_inner, d_state)   the SSM state
        conv_state: (B, d_inner, d_conv-1)  the last d_conv-1 conv inputs

        conv_state starts at zero to match forward(), where the convolution is
        left-padded with d_conv-1 zeros.

        device/dtype default to the module's own, so a .double() or .cuda()
        model does not silently get a float32/CPU cache.
        """
        ref = self.out_proj.weight
        kw = {
            "device": ref.device if device is None else device,
            "dtype": ref.dtype if dtype is None else dtype,
        }
        return (
            torch.zeros(batch_size, self.d_inner, self.d_state, **kw),
            torch.zeros(batch_size, self.d_inner, self.d_conv - 1, **kw),
        )

    def step(self, u_t, h, conv_state):
        """Advance one timestep. O(1) in sequence position.

        Args:
            u_t: (B, d_model) input for this timestep.
            h:   (B, d_inner, d_state) state after the previous timestep.
            conv_state: (B, d_inner, d_conv-1) previous d_conv-1 conv inputs.

        Returns:
            out: (B, d_model)
            (h, conv_state): updated cache for the next call.

        Must stay numerically identical to forward() at the same position -
        test_recurrent_equivalence in test_step.py enforces this.
        """
        xz = self.in_proj(u_t)
        x, z = xz.chunk(2, dim=-1)                       # each (B, d_inner)

        # Replicate the causal conv. In forward(), the input is padded with
        # d_conv-1 zeros and truncated to :L, so output[t] reads inputs
        # [t-(d_conv-1) .. t]. Appending x_t to conv_state gives exactly that
        # window, oldest first, matching the kernel's own ordering.
        window = torch.cat([conv_state, x.unsqueeze(-1)], dim=-1)  # (B, d_inner, d_conv)
        weight = self.conv1d.weight.squeeze(1)                     # (d_inner, d_conv)
        x = (window * weight).sum(dim=-1)                          # (B, d_inner)
        if self.conv1d.bias is not None:
            x = x + self.conv1d.bias
        conv_state = window[:, :, 1:]                              # drop the oldest

        x = self.activation(x)

        # Selection: identical projections to forward(), minus the length axis.
        x_dbl = self.x_proj(x)
        dt, B_ssm, C_ssm = torch.split(
            x_dbl, [self.dt_proj.in_features, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt))                 # (B, d_inner)

        A = -torch.exp(self.A_log.float())                # (d_inner, d_state)

        bar_A = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0))          # (B, d_inner, d_state)
        scan_x = (dt.unsqueeze(-1) * B_ssm.unsqueeze(1)) * x.unsqueeze(-1)

        # The recurrence itself - one step instead of a scan over L.
        h = bar_A * h + scan_x

        y = torch.sum(h * C_ssm.unsqueeze(1), dim=-1)     # (B, d_inner)
        y = y + x * self.D
        y = y * F.silu(z)
        out = self.out_proj(y)

        return out, (h, conv_state)