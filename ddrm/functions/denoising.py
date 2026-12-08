import torch
from tqdm import tqdm
import torchvision.utils as tvu
import os

def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
    return a

def efficient_generalized_steps(
    x,
    seq,
    model,
    b,
    H_funcs,
    y_0,
    sigma_0,
    etaB,
    etaA,
    etaC,
    cls_fn=None,
    classes=None,
    progress_cb=None,
    use_tqdm=True,
    theorem32_schedule=False,
):
    with torch.no_grad():
        #setup vectors used in the algorithm
        singulars = H_funcs.singulars()
        Sigma = torch.zeros(x.shape[1]*x.shape[2]*x.shape[3], device=x.device)
        Sigma[:singulars.shape[0]] = singulars
        U_t_y = H_funcs.Ut(y_0)
        s_y = singulars[:U_t_y.shape[-1]]
        Sig_inv_U_t_y = torch.where(
            s_y > 0,
            U_t_y / s_y.clamp_min(1e-12),
            torch.zeros_like(U_t_y),
        )

        #initialize x_T as given in the paper
        largest_alphas = compute_alpha(b, (torch.ones(x.size(0)) * seq[-1]).to(x.device).long())
        largest_sigmas = (1 - largest_alphas).sqrt() / largest_alphas.sqrt()
        large_singulars_index = torch.where(singulars * largest_sigmas[0, 0, 0, 0] > sigma_0)
        inv_singulars_and_zero = torch.zeros(x.shape[1] * x.shape[2] * x.shape[3]).to(singulars.device)
        if large_singulars_index[0].numel() > 0:
            inv_singulars_and_zero[large_singulars_index] = sigma_0 / singulars[large_singulars_index]
        inv_singulars_and_zero = inv_singulars_and_zero.view(1, -1)     

        # implement p(x_T | x_0, y) as given in the paper
        # if eigenvalue is too small, we just treat it as zero (only for init) 
        init_y = torch.zeros(x.shape[0], x.shape[1] * x.shape[2] * x.shape[3]).to(x.device)
        if large_singulars_index[0].numel() > 0:
            init_y[:, large_singulars_index[0]] = U_t_y[:, large_singulars_index[0]] / singulars[large_singulars_index].view(1, -1)
        init_y = init_y.view(*x.size())
        remaining_s = largest_sigmas.view(-1, 1) ** 2 - inv_singulars_and_zero ** 2
        remaining_s = remaining_s.view(x.shape[0], x.shape[1], x.shape[2], x.shape[3]).clamp_min(0.0).sqrt()
        init_y = init_y + remaining_s * x
        init_y = init_y / largest_sigmas
        
        #setup iteration variables
        x = H_funcs.V(init_y.view(x.size(0), -1)).view(*x.size())
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        x0_preds = []
        xs = [x]

        #iterate over the timesteps
        pairs = list(zip(reversed(seq), reversed(seq_next)))
        total_steps = len(pairs)
        iterator = tqdm(pairs) if use_tqdm else pairs
        for step_idx, (i, j) in enumerate(iterator):
            t = (torch.ones(n) * i).to(x.device)
            next_t = (torch.ones(n) * j).to(x.device)
            at = compute_alpha(b, t.long())
            at_next = compute_alpha(b, next_t.long())
            xt = xs[-1].to(x.device)
            use_bf16 = xt.is_cuda and torch.cuda.is_bf16_supported()
            xt_in = xt.to(memory_format=torch.channels_last) if use_bf16 else xt
            if cls_fn is None and classes is None:
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        et = model(xt_in, t)
                    et = et.float()
                else:
                    et = model(xt, t)
            elif cls_fn is None and classes is not None:
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        et = model(xt_in, t, classes)
                    et = et.float()
                else:
                    et = model(xt, t, classes)
            else:
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        et = model(xt_in, t, classes)
                    et = et.float()
                else:
                    et = model(xt, t, classes)
                if et.size(1) == 6:
                    et = et[:, :3]
                et = et - (1 - at).sqrt()[0, 0, 0, 0] * cls_fn(xt, t, classes)
            
            if et.size(1) == 6:
                et = et[:, :3]
            
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()

            #variational inference conditioned on y (strictly FP32)
            sigma = (1 - at).sqrt()[0, 0, 0, 0] / at.sqrt()[0, 0, 0, 0]
            sigma_next = (1 - at_next).sqrt()[0, 0, 0, 0] / at_next.sqrt()[0, 0, 0, 0]
            V_t_x0 = H_funcs.Vt(x0_t)
            SVt_x0 = (V_t_x0 * Sigma)[:, :U_t_y.shape[1]]

            falses = torch.zeros(V_t_x0.shape[1] - singulars.shape[0], dtype=torch.bool, device=xt.device)
            cond_before_lite = singulars * sigma_next > sigma_0
            cond_after_lite = singulars * sigma_next < sigma_0
            cond_before = torch.hstack((cond_before_lite, falses))
            cond_after = torch.hstack((cond_after_lite, falses))

            eff_etaA = 1.0 if theorem32_schedule else etaA
            eff_etaC = 1.0 if theorem32_schedule else etaC

            std_nextC = sigma_next * eff_etaC
            sigma_tilde_nextC = torch.sqrt((sigma_next ** 2 - std_nextC ** 2).clamp_min(0.0))

            std_nextA = sigma_next * eff_etaA
            sigma_tilde_nextA = torch.sqrt((sigma_next ** 2 - std_nextA ** 2).clamp_min(0.0))

            if cond_before_lite.any():
                if theorem32_schedule:
                    # Theorem 3.2 (exact ELBO equivalence to DDPM/DDIM):
                    # eta = 1 and eta_b(t, s_i) = 2 * sigma_t^2 / (sigma_t^2 + sigma_y^2 / s_i^2)
                    sig_t_sq = sigma_next ** 2
                    sig_y_over_s_sq = (sigma_0 ** 2) / (singulars[cond_before_lite] ** 2)
                    denom_th32 = (sig_t_sq + sig_y_over_s_sq).clamp_min(1e-12)
                    etaB_eff = (2.0 * sig_t_sq / denom_th32).view(1, -1)
                    # Exact identity: sqrt(a - b * (2a/(a+b))^2) = sqrt(a) * |a - b| / (a + b)
                    diff_sigma_t_nextB = (
                        sigma_next * (sig_t_sq - sig_y_over_s_sq).abs() / denom_th32
                    ).view(1, -1)
                else:
                    etaB_eff = etaB
                    diff_sigma_t_nextB = torch.sqrt(
                        (sigma_next ** 2 - (sigma_0 ** 2) / (singulars[cond_before_lite] ** 2) * (etaB ** 2)).clamp_min(0.0)
                    ).view(1, -1)
            else:
                etaB_eff = etaB
                diff_sigma_t_nextB = None

            #missing pixels
            Vt_xt_mod_next = V_t_x0 + sigma_tilde_nextC * H_funcs.Vt(et) + std_nextC * torch.randn_like(V_t_x0)

            #less noisy than y (after)
            if cond_after_lite.any() and sigma_0 > 0:
                Vt_xt_mod_next[:, cond_after] = (
                    V_t_x0[:, cond_after]
                    + sigma_tilde_nextA * ((U_t_y - SVt_x0) / sigma_0)[:, cond_after_lite]
                    + std_nextA * torch.randn_like(V_t_x0[:, cond_after])
                )
            
            #noisier than y (before)
            if cond_before_lite.any():
                Vt_xt_mod_next[:, cond_before] = (
                    Sig_inv_U_t_y[:, cond_before_lite] * etaB_eff
                    + (1.0 - etaB_eff) * V_t_x0[:, cond_before]
                    + diff_sigma_t_nextB * torch.randn_like(U_t_y)[:, cond_before_lite]
                )

            #aggregate all 3 cases and give next prediction
            xt_mod_next = H_funcs.V(Vt_xt_mod_next)
            xt_next = (at_next.sqrt()[0, 0, 0, 0] * xt_mod_next).view(*x.shape)

            x0_preds.append(x0_t.to(x.device))
            xs.append(xt_next.to(x.device))
            if progress_cb is not None:
                progress_cb(step_idx + 1, total_steps)

    return xs, x0_preds