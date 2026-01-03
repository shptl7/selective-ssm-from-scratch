import torch
import torch.nn as nn
import torch.nn.functional as F
from models.ssm_scan import parallel_scan

class SelectiveSSM(nn.Module):
    def __init__(self, d_model, d_state = 16, d_conv = 4, expand = 2):
        """
        Args:
            d_model: Input dimension.
            d_state: Latent state dimension (N in literature).
            d_conv: Convolution kernel size (for short-term local context).
            expand: Expansion factor (usually 2, making internal dim = 2 * d_model).
        """
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        self.d_state = d_state
        self.d_conv = d_conv

        # Input pojection
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)

        #Convolution for local context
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

        # Selective projection
        # x_proj projects the hidden state to [Delta, B, C]
        # dt_rank is usually d_model / 16
        dt_rank = max(1, self.d_model // 16)

        self.x_proj = nn.Linear(self.d_inner, dt_rank + d_state * 2, bias = False)

        # Projects delta from dt_rank back to d_inner
        self.dt_proj = nn.Linear(dt_rank, self.d_inner, bias=True)

        dt_init_std = 2.0 ** -0.5 * dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        nn.init.constant_(self.dt_proj.bias, 1.0)

        #Output Projection
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, u, return_internals = False):
        """
        Args:
            u: (Batch, Length, D_model)
        """
        B, L, D = u.shape

        #Expand input
        xz = self.in_proj(u)
        x,z = xz.chunk(2, dim = -1)

        #Convolution
        x = x.transpose(1,2) # Rearrange to (B, d_inner, L)
        x = self.conv1d(x)[:,:,:L] # keep the first L outputs (causal)
        x = x.transpose(1,2)
        x = self.activation(x)

        x = x.transpose(1,2) # Rearrange to (B, d_inner, L)
        x = self.conv1d(x)[:,:,:L] # keep the first L outputs (causal)
        x = x.transpose(1,2)
        x = self.activation(x)

        # Selction Mechanism
        x_dbl = self.x_proj(x)

        # Split into delta and SSM parts
        dt, B_ssm, C_ssm = torch.split(x_dbl, [self.dt_proj.in_features, self.d_state, self.d_state], dim=-1)

        dt = F.softplus(self.dt_proj(dt))

        # Discretization
        # A_log is (d_inner, d_state) -> exp() gives positive A -> negate gives negative A (decay)
        A = -torch.exp(self.A_log.float())   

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

        # perform parallel scan

        # Reshape to (Batch, Length, d_inner * d_state)
        bar_A_flat = bar_A.view(B, L, -1)
        scan_x_flat = scan_x.view(B, L, -1)
        
        # RUN THE ENGINE
        h_flat = parallel_scan(bar_A_flat, scan_x_flat)
        
        # Reshape back to (B, L, d_inner, d_state)
        h = h_flat.view(B, L, self.d_inner, self.d_state)

        # Compute Output (y = C*h + D*u)
        # C_ssm is (B, L, d_state)
        C_ssm_bs = C_ssm.unsqueeze(2) # (B, L, 1, d_state)
        
        # Project state to output: Sum over d_state dimension
        y = torch.sum(h * C_ssm_bs, dim=-1) # (B, L, d_inner)
        
        # Add skip connection D * u
        y = y + x * self.D
        
        # Gating (Mamba style) and Output Projection
        # Multiply by the "z" branch (gating mechanism)
        # y = y * self.activation(z)

        y = y * F.silu(z) # Explicit SiLU is often more stable than generic activation
        
        # Output projection
        out = self.out_proj(y)

        if return_internals:
            return out, {
                "delta": dt,      # The "Gate" (B, L, D_inner)
                "state": h,       # The Memory (B, L, D_inner, D_state)
                "z": z            # The Output Gate
            }

        return out
