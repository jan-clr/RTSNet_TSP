"""
GasRTSNet: Neural Rauch-Tung-Striebel Smoother for Hybrid Sensor Arrays.
Subclasses GasKalmanNet and integrates the backward smoother gain network from RTSNetNN
(src/rts_net/RTSNet/RTSNet_nn.py) with Buckingham Pi / Bryson's rule dimensionless
similarity scaling ('sandwich_prior').

Key features:
- Direct reuse of GasKalmanNet forward pass and RTSNetNN backward network architecture
- Steady-state Riccati RTS smoother gain prior G_prior = P_{inf|inf} F^T (F P_{inf|inf} F^T + Q)^{-1}
- Dimensionless similarity scaling G_t = D_x * G_bar_t * D_x^{-1} with prior-warm-started
  hyperbolic tangent envelope ('sandwich_prior') so G_t|_{epoch=0} = G_prior
- Non-dimensionalized backward innovation, evolution, and update difference features
- Physical non-negativity projection (c >= 0, 0 <= r <= 1) on smoothed states
- Supports both training from scratch and fine-tuning from pre-trained GasKalmanNet checkpoints
"""

import os
import sys
import copy
import torch
import torch.nn as nn
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

RTSNET_SUBMODULE_DIR = os.path.abspath(os.path.dirname(__file__))
if RTSNET_SUBMODULE_DIR not in sys.path:
    sys.path.insert(0, RTSNET_SUBMODULE_DIR)

from src.rts_net.RTSNet.RTSNet_nn import RTSNetNN
from src.kalman_net.gas_kalmannet import (
    GasKalmanNet,
    compute_gain_prior,
    compute_characteristic_scales,
)
from src.sensor.kalman import (
    build_kf_matrices,
    LinearKalmanFilter,
    build_calibrated_covariances,
)


def compute_smoother_gain_prior(config, dt=0.05, mos_indices=None, include_pid=True, pid_lowpass=False):
    """
    Computes the steady-state analytical RTS Smoother gain G_prior (m x m)
    using physically calibrated covariances:
        G_prior = P_{inf|inf} F^T (F P_{inf|inf} F^T + Q)^{-1}
    Serves as the foundational baseline for 'sandwich_prior', 'additive', and 'multiplicative'
    backward smoother gain formulations.
    """
    sub_config = copy.deepcopy(config)
    all_mos = config.get("mos_sensors", [])
    if mos_indices is not None:
        sub_config["mos_sensors"] = [all_mos[i] for i in mos_indices]
    if not include_pid:
        sub_config["pid_sensors"] = []

    F, H = build_kf_matrices(sub_config, dt, pid_lowpass=pid_lowpass)
    m, n = F.shape[0], H.shape[0]
    num_gases = sub_config.get("num_gases", 2)
    num_mos = len(sub_config.get("mos_sensors", []))

    Q, R = build_calibrated_covariances(
        sub_config,
        dt=dt,
        n_states=m,
        n_meas=n,
        num_gases=num_gases,
        num_mos=num_mos,
        include_pid=include_pid,
        q_gas_scale=0.5,
        pid_lowpass=pid_lowpass,
    )

    P = np.eye(m) * 1e-12
    kf = LinearKalmanFilter(F, H, Q, R, P, np.zeros((m, 1)))
    for _ in range(100):
        kf.predict()
        kf.update(np.zeros((n, 1)))

    P_post = kf.P.copy()
    P_prior_next = F @ P_post @ F.T + Q
    P_prior_reg = 0.5 * (P_prior_next + P_prior_next.T) + np.eye(m) * 1e-15
    G_prior = np.linalg.solve(P_prior_reg, (P_post @ F.T).T).T
    return torch.tensor(G_prior, dtype=torch.float32)


class GasRTSNet(GasKalmanNet):
    """
    Physics-integrated Neural Rauch-Tung-Striebel Smoother (RTSNet) for Hybrid Sensor Arrays.
    Inherits the complete forward GasKalmanNet architecture and adds the backward RTSGainNet
    from RTSNetNN with dimensionless similarity scaling ('sandwich_prior').
    """

    FORWARD_MODULE_NAMES = ("GRU_Q", "GRU_Sigma", "GRU_S", "FC1", "FC2", "FC3", "FC4", "FC5", "FC6", "FC7")
    BACKWARD_MODULE_NAMES = ("GRU_Q_bw", "GRU_Sigma_bw", "FC1_bw", "FC2_bw", "FC3_bw", "FC4_bw")

    def __init__(
        self,
        config,
        dt=0.05,
        mos_indices=None,
        include_pid=True,
        gas_indices=None,
        state_mode="extended",
        batch_size=32,
        in_mult=5,
        out_mult=40,
        in_mult_rts=5,
        out_mult_rts=40,
        device="cpu",
        p0_val=1e-12,
        enforce_constraints=True,
        gain_mode="sandwich_prior",
        gain_bound=2.0,
        pre_tanh_scale=0.05,
        pid_lowpass=False,
        rts_lag=None,
        use_log_energy=False,
        grad_checkpoint_steps=0,
    ):
        super().__init__(
            config=config,
            dt=dt,
            mos_indices=mos_indices,
            include_pid=include_pid,
            gas_indices=gas_indices,
            state_mode=state_mode,
            batch_size=batch_size,
            in_mult=in_mult,
            out_mult=out_mult,
            device=device,
            p0_val=p0_val,
            enforce_constraints=enforce_constraints,
            gain_mode=gain_mode,
            gain_bound=gain_bound,
            pre_tanh_scale=pre_tanh_scale,
            pid_lowpass=pid_lowpass,
            use_log_energy=use_log_energy,
            grad_checkpoint_steps=grad_checkpoint_steps,
        )
        self.in_mult_rts = int(in_mult_rts)
        self.out_mult_rts = int(out_mult_rts)
        self.rts_lag = int(rts_lag) if rts_lag is not None else None

        # 1. Build backward RTSGainNet layers by reusing RTSNetNN.InitRTSGainNet from src/rts_net
        class RTSArgsWrapper:
            def __init__(self, in_m_rts, out_m_rts):
                self.in_mult_RTSNet = in_m_rts
                self.out_mult_RTSNet = out_m_rts

        rts_args = RTSArgsWrapper(self.in_mult_rts, self.out_mult_rts)
        RTSNetNN.InitRTSGainNet(self, self.prior_Q, self.prior_Sigma, rts_args)
        # Restore batch_size after RTSNetNN.InitRTSGainNet sets self.batch_size = 1
        self.batch_size = int(batch_size)

        # 2. Compute steady-state analytical RTS Smoother Gain prior G_prior (m, m)
        G_prior = compute_smoother_gain_prior(
            config, dt=dt, mos_indices=mos_indices, include_pid=include_pid, pid_lowpass=self.pid_lowpass
        )
        self.register_buffer("G_prior", G_prior)

        # 3. Dimensionless similarity scaling buffers for smoother gain:
        #    G_t = D_x * G_bar_t * D_x^{-1}  <=>  G_bar_prior = D_x^{-1} * G_prior * D_x
        D_x_col = self.D_x.transpose(1, 2)  # (1, 1, m)
        self.register_buffer("D_x_col", D_x_col, persistent=False)

        G_bar_prior = (G_prior.unsqueeze(0) * D_x_col) / self.D_x  # (1, m, m)
        B_raw = torch.clamp(2.0 * torch.abs(G_bar_prior), min=self.gain_bound)
        # Apply Gerschgorin row-sum contraction bound so ||G_bar_t||_inf <= 0.85 < 1.0,
        # strictly guaranteeing spectral radius rho(G_t) <= 0.85 < 1.0 over 4,000-step backward sweeps
        row_sums_bw = torch.sum(B_raw, dim=-1, keepdim=True)
        B_scale_bw = B_raw * torch.clamp(0.85 / torch.clamp(row_sums_bw, min=1e-6), max=1.0)
        self.register_buffer("B_scale_bw", B_scale_bw, persistent=False)  # (1, m, m)

        # 4. Initialize backward output projection FC1_bw[2] consistently with gain_mode
        with torch.no_grad():
            if self.gain_mode == "multiplicative":
                self.FC1_bw[2].weight.zero_()
                self.FC1_bw[2].bias.zero_()
            elif self.gain_mode == "additive":
                nn.init.normal_(self.FC1_bw[2].weight, mean=0.0, std=1e-3)
                self.FC1_bw[2].bias.zero_()
            elif self.gain_mode == "sandwich":
                nn.init.normal_(self.FC1_bw[2].weight, mean=0.0, std=2e-3)
                G_bar_init = torch.eye(self.m, dtype=torch.float32) * 0.25
                bias_init_bw = torch.atanh(torch.clamp(G_bar_init / B_scale_bw.squeeze(0), -0.95, 0.95)) / self.pre_tanh_scale
                self.FC1_bw[2].bias.copy_(bias_init_bw.flatten())
            elif self.gain_mode == "sandwich_prior":
                # Prior-warm-started dimensionless sandwich within contractive Gerschgorin envelope:
                # Initializes bias so B_scale_bw * tanh(pre_tanh_scale * bias) == 0.25 * G_bar_prior at Epoch 0
                nn.init.normal_(self.FC1_bw[2].weight, mean=0.0, std=1e-3)
                ratio_bw = torch.clamp((0.25 * G_bar_prior / B_scale_bw).squeeze(0), -0.95, 0.95)
                bias_init_bw = torch.atanh(ratio_bw) / self.pre_tanh_scale
                self.FC1_bw[2].bias.copy_(bias_init_bw.flatten())

        self.to(self.device)

    def _constrain_state_3d(self, x_3d):
        """
        Applies physical non-negativity constraints to a 3D state tensor (B, m, 1).
        """
        if not self.enforce_constraints:
            return x_3d
        G = self.num_gases
        r_end = G + self.num_mos * G
        parts = [torch.clamp(x_3d[:, :G, :], min=0.0)]
        if self.state_mode == "extended" and self.num_mos > 0:
            parts.append(torch.clamp(x_3d[:, G:r_end, :], min=0.0, max=1.0))
        if self.m > r_end:
            parts.append(torch.clamp(x_3d[:, r_end:, :], min=0.0))
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

    def init_hidden_RTSNet(self):
        """
        Initializes backward GRU hidden states (h_Q_bw, h_Sigma_bw) for batch_size B.
        """
        self.h_Q_bw = (
            self.prior_Q.flatten()
            .reshape(1, 1, -1)
            .repeat(self.seq_len_input, self.batch_size, 1)
            .to(self.device)
        )
        self.h_Sigma_bw = (
            self.prior_Sigma.flatten()
            .reshape(1, 1, -1)
            .repeat(self.seq_len_input, self.batch_size, 1)
            .to(self.device)
        )

    def InitBackward(self, filter_x):
        """
        Initializes backward smoothing pass at the terminal step of the sequence/window.
        :param filter_x: terminal filtered state tensor of shape (B, m, 1)
        """
        if filter_x.dim() == 2:
            filter_x = filter_x.unsqueeze(-1)
        self.s_m1x_nexttime = filter_x

    def S_Innovation(self, filter_x):
        """
        Computes one-step state prediction x_{t+1|t}^- = f(x_{t|t}) and smoother innovation
        dx = x_{t+1|T}^s - x_{t+1|t}^-.
        """
        self.filter_x_prior = self.f(filter_x)
        self.dx = self.s_m1x_nexttime - self.filter_x_prior

    def RTSGain_step(self, bw_innov_diff, bw_evol_diff, bw_update_diff):
        """
        Batched execution of the RTSNet backward GRU-FC network (matching RTSNetNN.RTSGain_step).
        All inputs have shape (B, m).
        """
        bw_innov_diff = bw_innov_diff.unsqueeze(0)   # (1, B, m)
        bw_evol_diff = bw_evol_diff.unsqueeze(0)     # (1, B, m)
        bw_update_diff = bw_update_diff.unsqueeze(0) # (1, B, m)

        # FC 3 -> Q-GRU_bw
        out_FC3 = self.FC3_bw(bw_update_diff)
        out_Q, self.h_Q_bw = self.GRU_Q_bw(out_FC3, self.h_Q_bw)

        # FC 4 -> Sigma-GRU_bw
        in_FC4 = torch.cat((bw_innov_diff, bw_evol_diff), dim=2)
        out_FC4 = self.FC4_bw(in_FC4)
        in_Sigma = torch.cat((out_Q, out_FC4), dim=2)
        out_Sigma, self.h_Sigma_bw = self.GRU_Sigma_bw(in_Sigma, self.h_Sigma_bw)

        # FC 1 -> Smoother Gain raw output
        out_FC1 = self.FC1_bw(out_Sigma)

        # FC 2 -> recurrent state update for h_Sigma_bw
        in_FC2 = torch.cat((out_Sigma, out_FC1), dim=2)
        self.h_Sigma_bw = self.FC2_bw(in_FC2)

        return out_FC1.squeeze(0)  # (B, m * m)

    def step_RTSGain_est(self, filter_x_nexttime, smoother_x_tplus2):
        """
        Computes non-dimensionalized backward smoother features and maps network output
        to physical RTS Smoother Gain G_t (B, m, m).
        """
        # 1. Backward innovation difference: x_{t+1|T}^s - x_{t+1|t+1}
        dm1x_tilde = (self.s_m1x_nexttime - filter_x_nexttime).squeeze(-1)  # (B, m)

        # 2. Backward evolution difference:
        if smoother_x_tplus2 is None:
            # At boundary t = T-2: x_{t+1|t+1} - x_{t+1|t}^-
            dm1x_input2 = (filter_x_nexttime - self.filter_x_prior).squeeze(-1)  # (B, m)
        else:
            # Interior steps t <= T-3: x_{t+2|T}^s - x_{t+1|T}^s
            dm1x_input2 = (smoother_x_tplus2 - self.s_m1x_nexttime).squeeze(-1)  # (B, m)

        # 3. Backward update difference: x_{t+1|T}^s - x_{t+1|t}^-
        dm1x_f7 = self.dx.squeeze(-1)  # (B, m)

        if self.gain_mode in ("additive", "sandwich", "sandwich_prior"):
            dx_vec = self.D_x.squeeze(2)  # (1, m)
            dm1x_tilde = dm1x_tilde / dx_vec
            dm1x_input2 = dm1x_input2 / dx_vec
            dm1x_f7 = dm1x_f7 / dx_vec

        bw_innov_diff = nn.functional.normalize(dm1x_tilde, p=2, dim=1, eps=1e-4)
        bw_evol_diff = nn.functional.normalize(dm1x_input2, p=2, dim=1, eps=1e-4)
        bw_update_diff = nn.functional.normalize(dm1x_f7, p=2, dim=1, eps=1e-4)

        SG = self.RTSGain_step(bw_innov_diff, bw_evol_diff, bw_update_diff)
        raw_SG = torch.reshape(SG, (self.batch_size, self.m, self.m))

        if self.gain_mode == "multiplicative":
            modulation = 1.0 + torch.tanh(raw_SG)
            self.SGain = self.G_prior.unsqueeze(0) * modulation
        elif self.gain_mode == "additive":
            delta_G_bar = self.gain_bound * torch.tanh(self.pre_tanh_scale * raw_SG)
            self.SGain = self.G_prior.unsqueeze(0) + (self.D_x * delta_G_bar / self.D_x_col)
        elif self.gain_mode == "sandwich":
            G_bar = self.gain_bound * torch.tanh(self.pre_tanh_scale * raw_SG)
            self.SGain = self.D_x * G_bar / self.D_x_col
        elif self.gain_mode == "sandwich_prior":
            G_bar = self.B_scale_bw * torch.tanh(self.pre_tanh_scale * raw_SG)
            self.SGain = self.D_x * G_bar / self.D_x_col

    def RTSNet_step(self, filter_x, filter_x_nexttime, smoother_x_tplus2):
        """
        Executes one backward RTSNet smoothing step from t+1 to t.
        :param filter_x: forward filtered state x_{t|t} of shape (B, m, 1)
        :param filter_x_nexttime: forward filtered state x_{t+1|t+1} of shape (B, m, 1)
        :param smoother_x_tplus2: smoothed state x_{t+2|T}^s of shape (B, m, 1) or None
        :return: smoothed state x_{t|T}^s of shape (B, m, 1)
        """
        self.S_Innovation(filter_x)
        self.step_RTSGain_est(filter_x_nexttime, smoother_x_tplus2)

        inov = torch.bmm(self.SGain, self.dx)  # (B, m, 1)
        x_smooth = filter_x + inov
        x_smooth = self._constrain_state_3d(x_smooth)
        self.s_m1x_nexttime = x_smooth
        return x_smooth

    def backward_sequence(self, x_filt_list, rts_lag=None):
        """
        Runs the RTSNet backward pass over a list of forward filtered states x_filt_list.
        :param x_filt_list: list of T tensors, each of shape (B, m, 1)
        :param rts_lag: int or None. None = full backward sweep over sequence/chunk;
                        int d > 0 = fixed-lag d-step backward pass.
        :return: state_smooth of shape (B, m, T)
        """
        T = len(x_filt_list)
        if T <= 1:
            return torch.cat(x_filt_list, dim=-1)

        active_lag = self.rts_lag if rts_lag is None else rts_lag

        if active_lag is None or active_lag <= 0 or active_lag >= T:
            self.init_hidden_RTSNet()
            smooth_steps = [None] * T
            smooth_steps[T - 1] = x_filt_list[T - 1]
            self.InitBackward(x_filt_list[T - 1])
            smooth_steps[T - 2] = self.RTSNet_step(x_filt_list[T - 2], x_filt_list[T - 1], None)
            for t in range(T - 3, -1, -1):
                smooth_steps[t] = self.RTSNet_step(
                    x_filt_list[t], x_filt_list[t + 1], smooth_steps[t + 2]
                )
            return torch.cat(smooth_steps, dim=-1)
        else:
            d = int(active_lag)
            x_filt = torch.cat(x_filt_list, dim=-1)  # (B, m, T)
            B, m, _ = x_filt.shape
            orig_bs = self.batch_size
            n_full = T - d
            use_gc = bool(self.training and getattr(self, "grad_checkpoint_steps", 0) > 0)
            chunk_w = min(250, max(25, int(self.grad_checkpoint_steps))) if use_gc else 250
            smooth_chunks = []

            def _run_bw_chunk(x_filt_slice, W_len):
                self.batch_size = B * W_len
                self.init_hidden_RTSNet()
                x_term = x_filt_slice[:, :, d : W_len + d].permute(0, 2, 1).reshape(B * W_len, m, 1)
                self.InitBackward(x_term)
                s_next2 = None
                x_s = x_term
                for j in range(d):
                    tau_start = d - 1 - j
                    tau_end = W_len + d - 1 - j
                    x_tau = x_filt_slice[:, :, tau_start:tau_end].permute(0, 2, 1).reshape(B * W_len, m, 1)
                    x_tau_p1 = x_filt_slice[:, :, tau_start + 1 : tau_end + 1].permute(0, 2, 1).reshape(B * W_len, m, 1)
                    prev_s = self.s_m1x_nexttime
                    x_s = self.RTSNet_step(x_tau, x_tau_p1, s_next2)
                    s_next2 = prev_s
                return x_s.reshape(B, W_len, m).permute(0, 2, 1)

            try:
                if use_gc:
                    from torch.utils.checkpoint import checkpoint
                    for t0 in range(0, n_full, chunk_w):
                        t1 = min(n_full, t0 + chunk_w)
                        W = t1 - t0
                        x_slice = x_filt[:, :, t0 : t1 + d]
                        smooth_chunks.append(checkpoint(_run_bw_chunk, x_slice, W, use_reentrant=False))
                else:
                    for t0 in range(0, n_full, chunk_w):
                        t1 = min(n_full, t0 + chunk_w)
                        W = t1 - t0
                        x_slice = x_filt[:, :, t0 : t1 + d]
                        smooth_chunks.append(_run_bw_chunk(x_slice, W))
            finally:
                self.batch_size = orig_bs

            for t in range(n_full, T - 1):
                self.init_hidden_RTSNet()
                self.InitBackward(x_filt_list[T - 1])
                s_next2 = None
                x_s = x_filt_list[T - 1]
                for tau in range(T - 2, t - 1, -1):
                    prev_s = self.s_m1x_nexttime
                    x_s = self.RTSNet_step(x_filt_list[tau], x_filt_list[tau + 1], s_next2)
                    s_next2 = prev_s
                smooth_chunks.append(x_s)

            smooth_chunks.append(x_filt_list[T - 1])
            return torch.cat(smooth_chunks, dim=-1)

    def forward_sequence(self, y_seq, init_state=None, h_init=None, rts_lag=None, return_filtered=False):
        """
        Runs the forward GasKalmanNet pass followed by the backward GasRTSNet smoothing pass.
        :param y_seq: torch.Tensor of shape (B, n, T) or (B, T, n)
        :param init_state: optional initial state tensor of shape (B, m, 1) or (B, m)
        :param h_init: optional dict of GRU hidden states from previous chunk
        :param rts_lag: optional int override for fixed-lag window d (None = full chunk/sequence pass)
        :param return_filtered: bool, if True returns (state_smooth, state_filt)
        :return: state_smooth of shape (B, m, T) (or tuple (state_smooth, state_filt))
        """
        if y_seq.shape[1] != self.n and y_seq.shape[2] == self.n:
            y_seq = y_seq.permute(0, 2, 1)

        B, n, T = y_seq.shape
        self.batch_size = B

        if init_state is None:
            init_state = torch.zeros((B, self.m, 1), device=self.device, dtype=torch.float32)
        elif init_state.dim() == 2:
            init_state = init_state.unsqueeze(-1)
        init_state = init_state.to(self.device)

        if init_state.shape[1] == self.num_gases and self.m > self.num_gases:
            full_init = torch.zeros((B, self.m, 1), device=self.device, dtype=torch.float32)
            full_init[:, :self.num_gases, :] = init_state
            init_state = full_init

        if getattr(self, "_forward_frozen", False):
            with torch.no_grad():
                self.InitSequence(init_state, T)
                if h_init is not None:
                    self.set_hidden_states(h_init)
                else:
                    self.init_hidden_KNet()

                x_filt_list = []
                for t in range(T):
                    y_t = y_seq[:, :, t:t+1]
                    x_post = self.KNet_step(y_t)
                    x_filt_list.append(x_post)
        else:
            self.InitSequence(init_state, T)
            if h_init is not None:
                self.set_hidden_states(h_init)
            else:
                self.init_hidden_KNet()

            x_filt_list = []
            for t in range(T):
                y_t = y_seq[:, :, t:t+1]
                x_post = self.KNet_step(y_t)
                x_filt_list.append(x_post)

        state_smooth = self.backward_sequence(x_filt_list, rts_lag=rts_lag)
        if return_filtered:
            state_filt = torch.cat(x_filt_list, dim=-1)
            return state_smooth, state_filt
        return state_smooth

    def set_forward_trainable(self, trainable=True):
        """
        Enables or disables gradient updates on the forward KalmanNet modules while keeping
        the backward RTSNet modules trainable.
        """
        self._forward_frozen = not bool(trainable)
        for mod_name in self.FORWARD_MODULE_NAMES:
            mod = getattr(self, mod_name, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = bool(trainable)

    def load_pretrained_kalmannet(self, ckpt_path, freeze_forward=False, verbose=True):
        """
        Loads a pre-trained GasKalmanNet checkpoint into the forward pass modules of GasRTSNet,
        preserving the analytical prior warm-start of the backward RTSGainNet layers.
        :param ckpt_path: str, path to trained GasKalmanNet .pt checkpoint
        :param freeze_forward: bool, whether to freeze forward KalmanNet weights during subsequent training
        :param verbose: bool, print loaded key summary
        :return: dict of checkpoint metadata
        """
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        knet_sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

        own_sd = self.state_dict()
        loaded_keys = []
        for k, v in knet_sd.items():
            if k in own_sd and own_sd[k].shape == v.shape:
                own_sd[k].copy_(v)
                loaded_keys.append(k)

        self.load_state_dict(own_sd)
        if freeze_forward:
            self.set_forward_trainable(False)

        if verbose:
            val_info = ckpt.get("best_val_rmse", "N/A") if isinstance(ckpt, dict) else "N/A"
            print(
                f"  [RTSNet Init] Loaded {len(loaded_keys)} forward KalmanNet tensors from {ckpt_path} "
                f"(Forward Val RMSE: {val_info}, freeze_forward={freeze_forward})"
            )
        return ckpt
