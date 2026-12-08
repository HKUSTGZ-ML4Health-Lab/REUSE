import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_sum, scatter_mean
from tqdm.auto import tqdm

from models.common import compose_context, ShiftedSoftplus, compose_context_deep_compose
from models.egnn import EGNN
from models.uni_transformer import UniTransformerO2TwoUpdateGeneral


def get_refine_net(refine_net_type, config):
    if refine_net_type == 'uni_o2':
        refine_net = UniTransformerO2TwoUpdateGeneral(
            num_blocks=config.num_blocks,
            num_layers=config.num_layers,
            hidden_dim=config.hidden_dim,
            n_heads=config.n_heads,
            k=config.knn,
            edge_feat_dim=config.edge_feat_dim,
            num_r_gaussian=config.num_r_gaussian,
            num_node_types=config.num_node_types,
            act_fn=config.act_fn,
            norm=config.norm,
            cutoff_mode=config.cutoff_mode,
            ew_net_type=config.ew_net_type,
            num_x2h=config.num_x2h,
            num_h2x=config.num_h2x,
            r_max=config.r_max,
            x2h_out_fc=config.x2h_out_fc,
            sync_twoup=config.sync_twoup
        )
    elif refine_net_type == 'egnn':
        refine_net = EGNN(
            num_layers=config.num_layers,
            hidden_dim=config.hidden_dim,
            edge_feat_dim=config.edge_feat_dim,
            num_r_gaussian=1,
            k=config.knn,
            cutoff_mode=config.cutoff_mode
        )
    else:
        raise ValueError(refine_net_type)
    return refine_net


def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (
                np.linspace(
                    beta_start ** 0.5,
                    beta_end ** 0.5,
                    num_diffusion_timesteps,
                    dtype=np.float64,
                )
                ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas = (alphas_cumprod[1:] / alphas_cumprod[:-1])

    alphas = np.clip(alphas, a_min=0.001, a_max=1.)

    # Use sqrt of this, so the alpha in our paper is the alpha_sqrt from the
    # Gaussian diffusion in Ho et al.
    alphas = np.sqrt(alphas)
    return alphas


def get_distance(pos, edge_index):
    return (pos[edge_index[0]] - pos[edge_index[1]]).norm(dim=-1)


def to_torch_const(x):
    x = torch.from_numpy(x).float()
    x = nn.Parameter(x, requires_grad=False)
    return x


def safe_eval_compose_weight(code, t_value):
    if not code:
        return None
    try:
        value = float(eval(code, {"__builtins__": {}, "math": math}, {"t": float(t_value)}))
    except Exception:
        return None
    if not np.isfinite(value):
        return None
    return value


def get_compose_weights(compose_policy, t_value):
    if not compose_policy:
        return 0.5, 0.5

    w_a_raw = safe_eval_compose_weight(compose_policy.get('w_A_code'), t_value)
    w_b_raw = safe_eval_compose_weight(compose_policy.get('w_B_code'), t_value)
    if w_a_raw is None or w_b_raw is None:
        return 0.5, 0.5

    w_a_raw = max(0.0, w_a_raw)
    w_b_raw = max(0.0, w_b_raw)
    denom = w_a_raw + w_b_raw
    if denom <= 1e-8:
        return 0.5, 0.5

    w_a_raw /= denom
    w_b_raw /= denom

    strength = float(compose_policy.get('strength', 0.35))
    strength = min(max(strength, 0.0), 1.0)
    min_share = float(compose_policy.get('min_share', 0.20))
    min_share = min(max(min_share, 0.0), 0.49)

    w_a = (1.0 - strength) * 0.5 + strength * w_a_raw
    w_b = (1.0 - strength) * 0.5 + strength * w_b_raw

    w_a = min(max(w_a, min_share), 1.0 - min_share)
    w_b = min(max(w_b, min_share), 1.0 - min_share)
    norm = w_a + w_b
    return w_a / norm, w_b / norm


def skew_symmetric_matrix(vec):
    return torch.stack([
        torch.stack([torch.zeros((), device=vec.device, dtype=vec.dtype), -vec[2], vec[1]]),
        torch.stack([vec[2], torch.zeros((), device=vec.device, dtype=vec.dtype), -vec[0]]),
        torch.stack([-vec[1], vec[0], torch.zeros((), device=vec.device, dtype=vec.dtype)]),
    ])


def rotvec_to_matrix(rotvec):
    theta = torch.linalg.norm(rotvec)
    eye = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype)
    k_mat = skew_symmetric_matrix(rotvec)
    theta_sq = theta * theta
    if theta.item() < 1e-6:
        sin_scale = 1.0 - theta_sq / 6.0
        cos_scale = 0.5 - theta_sq / 24.0
    else:
        sin_scale = torch.sin(theta) / theta
        cos_scale = (1.0 - torch.cos(theta)) / theta_sq
    return eye + sin_scale * k_mat + cos_scale * (k_mat @ k_mat)


def apply_rigid_transform(pos, rotation_matrix=None, translation=None):
    if rotation_matrix is not None:
        pos = torch.matmul(pos, rotation_matrix.transpose(0, 1))
    if translation is not None:
        pos = pos + translation.view(1, 3)
    return pos


def mean_graph_cosine(score_a, score_b, batch):
    num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
    cos_terms = []
    for graph_idx in range(num_graphs):
        mask = batch == graph_idx
        if not torch.any(mask):
            continue
        flat_a = score_a[mask].reshape(1, -1)
        flat_b = score_b[mask].reshape(1, -1)
        cos_terms.append(F.cosine_similarity(flat_a, flat_b, dim=-1))
    if not cos_terms:
        return score_a.new_tensor(0.0)
    return torch.cat(cos_terms, dim=0).mean()


def mean_graph_l2_norm(score, batch):
    num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
    norms = []
    for graph_idx in range(num_graphs):
        mask = batch == graph_idx
        if not torch.any(mask):
            continue
        norms.append(score[mask].reshape(-1).norm(p=2).unsqueeze(0))
    if not norms:
        return score.new_tensor(0.0)
    return torch.cat(norms, dim=0).mean()


def authority_blend_factor(progress, peak=0.45, final=0.20):
    progress = float(min(max(progress, 0.0), 1.0))
    if progress < 0.3:
        return peak * (progress / 0.3)
    if progress < 0.7:
        return peak
    return peak + (final - peak) * ((progress - 0.7) / 0.3)


def stable_authority_weights(score_a, score_b, batch, t_index, num_timesteps,
                             tau0=0.7, min_tau=0.15, min_share=0.25,
                             max_delta=0.12, authority_power=1.0):
    norm_a = mean_graph_l2_norm(score_a, batch)
    norm_b = mean_graph_l2_norm(score_b, batch)
    total_norm = torch.clamp(norm_a + norm_b, min=1e-8)
    progress = 1.0 - (float(t_index) / float(max(num_timesteps - 1, 1)))
    tau = max(float(tau0) * (1.0 - 0.5 * progress), float(min_tau))
    normalized_gap = (norm_a - norm_b) / total_norm
    stage_delta = float(max_delta) * ((1.0 - abs(progress - 0.5) * 2.0) ** float(authority_power))
    raw_delta = stage_delta * torch.tanh(normalized_gap / tau)
    weight_a = torch.clamp(score_a.new_tensor(0.5) + raw_delta, min=min_share, max=1.0 - min_share)
    weight_b = score_a.new_tensor(1.0) - weight_a
    return weight_a, weight_b, {
        'norm_a': float(norm_a.detach().cpu()),
        'norm_b': float(norm_b.detach().cpu()),
        'tau': float(tau),
        'normalized_gap': float(normalized_gap.detach().cpu()),
        'progress': float(progress),
        'stage_delta': float(stage_delta),
    }


def lambda_manifold_weights(score_a, score_b, batch, t_index, num_timesteps,
                            prev_lambda, anchor_lambda,
                            tau0=0.7, min_tau=0.15, min_share=0.25,
                            max_delta=0.12, lambda_inertia=0.80,
                            anchor_pull=0.18, conflict_scale=0.20,
                            conflict_gate=0.25):
    norm_a = mean_graph_l2_norm(score_a, batch)
    norm_b = mean_graph_l2_norm(score_b, batch)
    total_norm = torch.clamp(norm_a + norm_b, min=1e-8)
    progress = 1.0 - (float(t_index) / float(max(num_timesteps - 1, 1)))
    tau = max(float(tau0) * (1.0 - 0.5 * progress), float(min_tau))
    conflict = torch.clamp(1.0 - mean_graph_cosine(score_a, score_b, batch), min=0.0)
    normalized_gap = (norm_a - norm_b) / total_norm
    stage_delta = float(max_delta) * (0.35 + 0.65 * (1.0 - abs(progress - 0.5) * 2.0))
    lambda_target = score_a.new_tensor(0.5) + stage_delta * torch.tanh(normalized_gap / tau)
    conflict_push = float(conflict_scale) * max(float(conflict.detach().cpu()) - float(conflict_gate), 0.0)
    effective_anchor_pull = min(0.75, max(0.0, float(anchor_pull) + conflict_push))
    lambda_target = (1.0 - effective_anchor_pull) * lambda_target + effective_anchor_pull * score_a.new_tensor(anchor_lambda)
    lambda_state = float(lambda_inertia) * prev_lambda + (1.0 - float(lambda_inertia)) * lambda_target
    lambda_state = torch.clamp(lambda_state, min=min_share, max=1.0 - min_share)
    return lambda_state, score_a.new_tensor(1.0) - lambda_state, {
        'norm_a': float(norm_a.detach().cpu()),
        'norm_b': float(norm_b.detach().cpu()),
        'tau': float(tau),
        'conflict': float(conflict.detach().cpu()),
        'normalized_gap': float(normalized_gap.detach().cpu()),
        'progress': float(progress),
        'stage_delta': float(stage_delta),
        'lambda_target': float(lambda_target.detach().cpu()),
        'anchor_lambda': float(anchor_lambda),
        'effective_anchor_pull': float(effective_anchor_pull),
    }


def center_pos(protein_pos, ligand_pos, batch_protein, batch_ligand, mode='protein'):
    if mode == 'none':
        offset = 0.
        pass
    elif mode == 'protein':
        offset = scatter_mean(protein_pos, batch_protein, dim=0)
        protein_pos = protein_pos - offset[batch_protein]
        ligand_pos = ligand_pos - offset[batch_ligand]
    else:
        raise NotImplementedError
    return protein_pos, ligand_pos, offset

def center_pos_compose(protein_pos_1, protein_pos_2, 
                       ligand_pos, 
                       batch_protein_1, batch_protein_2, 
                       batch_ligand, mode='protein'):
    if mode == 'none':
        offset = 0.
        pass
    elif mode == 'protein':
        offset_1 = scatter_mean(protein_pos_1, batch_protein_1, dim=0)
        offset_2 = scatter_mean(protein_pos_2, batch_protein_2, dim=0)
        offset = (offset_1 + offset_2) / 2.

        protein_pos_1 = protein_pos_1 - offset[batch_protein_1]
        protein_pos_2 = protein_pos_2 - offset[batch_protein_2]

        ligand_pos = ligand_pos - offset[batch_ligand]
    else:
        raise NotImplementedError
    return protein_pos_1, protein_pos_2, ligand_pos, offset

def center_pos_inpaint(protein_pos, ligand_pos, frag_pos, batch_protein, batch_ligand, batch_frag, mode='protein'):
    if mode == 'none':
        offset = 0.
        pass
    elif mode == 'protein':
        offset = scatter_mean(protein_pos, batch_protein, dim=0)
        protein_pos = protein_pos - offset[batch_protein]
        ligand_pos = ligand_pos - offset[batch_ligand]
        frag_pos = frag_pos - offset[batch_frag]
    else:
        raise NotImplementedError
    return protein_pos, ligand_pos, frag_pos, offset


# %% categorical diffusion related
def index_to_log_onehot(x, num_classes):
    assert x.max().item() < num_classes, f'Error: {x.max().item()} >= {num_classes}'
    x_onehot = F.one_hot(x, num_classes)
    # permute_order = (0, -1) + tuple(range(1, len(x.size())))
    # x_onehot = x_onehot.permute(permute_order)
    log_x = torch.log(x_onehot.float().clamp(min=1e-30))
    return log_x


def log_onehot_to_index(log_x):
    return log_x.argmax(1)


def categorical_kl(log_prob1, log_prob2):
    kl = (log_prob1.exp() * (log_prob1 - log_prob2)).sum(dim=1)
    return kl


def log_categorical(log_x_start, log_prob):
    return (log_x_start.exp() * log_prob).sum(dim=1)


def normal_kl(mean1, logvar1, mean2, logvar2):
    """
    KL divergence between normal distributions parameterized by mean and log-variance.
    """
    kl = 0.5 * (-1.0 + logvar2 - logvar1 + torch.exp(logvar1 - logvar2) + (mean1 - mean2) ** 2 * torch.exp(-logvar2))
    return kl.sum(-1)


def log_normal(values, means, log_scales):
    var = torch.exp(log_scales * 2)
    log_prob = -((values - means) ** 2) / (2 * var) - log_scales - np.log(np.sqrt(2 * np.pi))
    return log_prob.sum(-1)


def log_sample_categorical(logits):
    uniform = torch.rand_like(logits)
    gumbel_noise = -torch.log(-torch.log(uniform + 1e-30) + 1e-30)
    sample_index = (gumbel_noise + logits).argmax(dim=-1)
    # sample_onehot = F.one_hot(sample, self.num_classes)
    # log_sample = index_to_log_onehot(sample, self.num_classes)
    return sample_index


def log_1_min_a(a):
    return np.log(1 - np.exp(a) + 1e-40)


def log_add_exp(a, b):
    maximum = torch.max(a, b)
    return maximum + torch.log(torch.exp(a - maximum) + torch.exp(b - maximum))


# %%


# Time embedding
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


# Model
class ScorePosNet3D(nn.Module):

    def __init__(self, config, protein_atom_feature_dim, ligand_atom_feature_dim):
        super().__init__()
        self.config = config

        # variance schedule
        self.model_mean_type = config.model_mean_type  # ['noise', 'C0']
        self.loss_v_weight = config.loss_v_weight
        # self.v_mode = config.v_mode
        # assert self.v_mode == 'categorical'
        # self.v_net_type = getattr(config, 'v_net_type', 'mlp')
        # self.bond_loss = getattr(config, 'bond_loss', False)
        # self.bond_net_type = getattr(config, 'bond_net_type', 'pre_att')
        # self.loss_bond_weight = getattr(config, 'loss_bond_weight', 0.)
        # self.loss_non_bond_weight = getattr(config, 'loss_non_bond_weight', 0.)

        self.sample_time_method = config.sample_time_method  # ['importance', 'symmetric']
        # self.loss_pos_type = config.loss_pos_type  # ['mse', 'kl']
        # print(f'Loss pos mode {self.loss_pos_type} applied!')
        # print(f'Loss bond net type: {self.bond_net_type} '
        #       f'bond weight: {self.loss_bond_weight} non bond weight: {self.loss_non_bond_weight}')

        if config.beta_schedule == 'cosine':
            alphas = cosine_beta_schedule(config.num_diffusion_timesteps, config.pos_beta_s) ** 2
            # print('cosine pos alpha schedule applied!')
            betas = 1. - alphas
        else:
            betas = get_beta_schedule(
                beta_schedule=config.beta_schedule,
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                num_diffusion_timesteps=config.num_diffusion_timesteps,
            )
            alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        self.betas = to_torch_const(betas)
        self.num_timesteps = self.betas.size(0)
        self.alphas_cumprod = to_torch_const(alphas_cumprod)
        self.alphas_cumprod_prev = to_torch_const(alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = to_torch_const(np.sqrt(alphas_cumprod))
        self.sqrt_one_minus_alphas_cumprod = to_torch_const(np.sqrt(1. - alphas_cumprod))
        self.sqrt_recip_alphas_cumprod = to_torch_const(np.sqrt(1. / alphas_cumprod))
        self.sqrt_recipm1_alphas_cumprod = to_torch_const(np.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.posterior_mean_c0_coef = to_torch_const(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.posterior_mean_ct_coef = to_torch_const(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))
        # log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.posterior_var = to_torch_const(posterior_variance)
        self.posterior_logvar = to_torch_const(np.log(np.append(self.posterior_var[1], self.posterior_var[1:])))

        # atom type diffusion schedule in log space
        if config.v_beta_schedule == 'cosine':
            alphas_v = cosine_beta_schedule(self.num_timesteps, config.v_beta_s)
            # print('cosine v alpha schedule applied!')
        else:
            raise NotImplementedError
        log_alphas_v = np.log(alphas_v)
        log_alphas_cumprod_v = np.cumsum(log_alphas_v)
        self.log_alphas_v = to_torch_const(log_alphas_v)
        self.log_one_minus_alphas_v = to_torch_const(log_1_min_a(log_alphas_v))
        self.log_alphas_cumprod_v = to_torch_const(log_alphas_cumprod_v)
        self.log_one_minus_alphas_cumprod_v = to_torch_const(log_1_min_a(log_alphas_cumprod_v))

        self.register_buffer('Lt_history', torch.zeros(self.num_timesteps))
        self.register_buffer('Lt_count', torch.zeros(self.num_timesteps))

        # model definition
        self.hidden_dim = config.hidden_dim
        self.num_classes = ligand_atom_feature_dim
        if self.config.node_indicator:
            emb_dim = self.hidden_dim - 1
        else:
            emb_dim = self.hidden_dim

        # atom embedding
        self.protein_atom_emb = nn.Linear(protein_atom_feature_dim, emb_dim)

        # center pos
        self.center_pos_mode = config.center_pos_mode  # ['none', 'protein']

        # time embedding
        self.time_emb_dim = config.time_emb_dim
        self.time_emb_mode = config.time_emb_mode  # ['simple', 'sin']
        if self.time_emb_dim > 0:
            if self.time_emb_mode == 'simple':
                self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim + 1, emb_dim)
            elif self.time_emb_mode == 'sin':
                self.time_emb = nn.Sequential(
                    SinusoidalPosEmb(self.time_emb_dim),
                    nn.Linear(self.time_emb_dim, self.time_emb_dim * 4),
                    nn.GELU(),
                    nn.Linear(self.time_emb_dim * 4, self.time_emb_dim)
                )
                self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim + self.time_emb_dim, emb_dim)
            else:
                raise NotImplementedError
        else:
            self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim, emb_dim)

        self.refine_net_type = config.model_type
        self.refine_net = get_refine_net(self.refine_net_type, config)
        self.v_inference = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            ShiftedSoftplus(),
            nn.Linear(self.hidden_dim, ligand_atom_feature_dim),
        )

    def forward(self, protein_pos, protein_v, batch_protein, init_ligand_pos, init_ligand_v, batch_ligand,
                time_step=None, return_all=False, fix_x=False):

        batch_size = batch_protein.max().item() + 1
        init_ligand_v = F.one_hot(init_ligand_v, self.num_classes).float()
        # time embedding
        if self.time_emb_dim > 0:
            if self.time_emb_mode == 'simple':
                input_ligand_feat = torch.cat([
                    init_ligand_v,
                    (time_step / self.num_timesteps)[batch_ligand].unsqueeze(-1)
                ], -1)
            elif self.time_emb_mode == 'sin':
                time_feat = self.time_emb(time_step)
                input_ligand_feat = torch.cat([init_ligand_v, time_feat], -1)
            else:
                raise NotImplementedError
        else:
            input_ligand_feat = init_ligand_v

        h_protein = self.protein_atom_emb(protein_v)
        init_ligand_h = self.ligand_atom_emb(input_ligand_feat)

        if self.config.node_indicator:
            h_protein = torch.cat([h_protein, torch.zeros(len(h_protein), 1).to(h_protein)], -1)
            init_ligand_h = torch.cat([init_ligand_h, torch.ones(len(init_ligand_h), 1).to(h_protein)], -1)

        h_all, pos_all, batch_all, mask_ligand = compose_context(
            h_protein=h_protein,
            h_ligand=init_ligand_h,
            pos_protein=protein_pos,
            pos_ligand=init_ligand_pos,
            batch_protein=batch_protein,
            batch_ligand=batch_ligand,
        )

        outputs = self.refine_net(h_all, pos_all, mask_ligand, batch_all, return_all=return_all, fix_x=fix_x)
        final_pos, final_h = outputs['x'], outputs['h']
        final_ligand_pos, final_ligand_h = final_pos[mask_ligand], final_h[mask_ligand]
        final_ligand_v = self.v_inference(final_ligand_h)

        preds = {
            'pred_ligand_pos': final_ligand_pos,
            'pred_ligand_v': final_ligand_v,
            'final_h': final_h,
            'final_ligand_h': final_ligand_h
        }
        if return_all:
            final_all_pos, final_all_h = outputs['all_x'], outputs['all_h']
            final_all_ligand_pos = [pos[mask_ligand] for pos in final_all_pos]
            final_all_ligand_v = [self.v_inference(h[mask_ligand]) for h in final_all_h]
            preds.update({
                'layer_pred_ligand_pos': final_all_ligand_pos,
                'layer_pred_ligand_v': final_all_ligand_v
            })
        return preds

    def forward_deep_compose(self, 
                             protein_pos_1, protein_v_1, batch_protein_1, 
                             protein_pos_2, protein_v_2, batch_protein_2, 
                             init_ligand_pos, init_ligand_v, batch_ligand,
                time_step=None, return_all=False, fix_x=False):

        batch_size = batch_protein_1.max().item() + 1

        init_ligand_v = F.one_hot(init_ligand_v, self.num_classes).float()
        # time embedding
        if self.time_emb_dim > 0:
            if self.time_emb_mode == 'simple':
                input_ligand_feat = torch.cat([
                    init_ligand_v,
                    (time_step / self.num_timesteps)[batch_ligand].unsqueeze(-1)
                ], -1)
            elif self.time_emb_mode == 'sin':
                time_feat = self.time_emb(time_step)
                input_ligand_feat = torch.cat([init_ligand_v, time_feat], -1)
            else:
                raise NotImplementedError
        else:
            input_ligand_feat = init_ligand_v

        h_protein_1 = self.protein_atom_emb(protein_v_1)
        h_protein_2 = self.protein_atom_emb(protein_v_2)
        init_ligand_h = self.ligand_atom_emb(input_ligand_feat)

        if self.config.node_indicator:
            h_protein_1 = torch.cat([h_protein_1, torch.zeros(len(h_protein_1), 1).to(h_protein_1)], -1)
            h_protein_2 = torch.cat([h_protein_2, torch.zeros(len(h_protein_2), 1).to(h_protein_2)], -1)
            init_ligand_h = torch.cat([init_ligand_h, torch.ones(len(init_ligand_h), 1).to(h_protein_1)], -1)

        # h_all, pos_all, batch_all, mask_ligand 
        h_all_1, h_all_2, pos_all_1, pos_all_2, batch_all_1, batch_all_2, mask_ligand_1, mask_ligand_2 = \
            compose_context_deep_compose(
                h_protein_1=h_protein_1,
                h_protein_2=h_protein_2,
                h_ligand=init_ligand_h,
                pos_protein_1=protein_pos_1,
                pos_protein_2=protein_pos_2,
                pos_ligand=init_ligand_pos,
                batch_protein_1=batch_protein_1,
                batch_protein_2=batch_protein_2,
                batch_ligand=batch_ligand,
                # h_protein=h_protein,
                # h_ligand=init_ligand_h,
                # pos_protein=protein_pos,
                # pos_ligand=init_ligand_pos,
                # batch_protein=batch_protein,
                # batch_ligand=batch_ligand,
            )
            
        # print(h_all_1.shape)
        # print(h_all_2.shape)
        # [5186, 128]                                                                                                                                                                                                                                | 0/1000 [00:00<?, ?it/s]
        # [4386, 128]

        assert isinstance(self.refine_net, UniTransformerO2TwoUpdateGeneral)
        outputs = self.refine_net.forward_deep_compose(
            h_all_1, h_all_2, 
            pos_all_1, pos_all_2, 
            mask_ligand_1, mask_ligand_2,
            batch_all_1, batch_all_2,
            return_all=return_all, fix_x=fix_x)

        
        # final_pos, final_h = outputs['x'], outputs['h']
        final_pos_1, final_h_1 = outputs['x_1'], outputs['h_1']
        final_pos_2, final_h_2 = outputs['x_2'], outputs['h_2']
        
        # final_ligand_pos, final_ligand_h = final_pos[mask_ligand], final_h[mask_ligand]
        final_ligand_pos, final_ligand_h = final_pos_1[mask_ligand_1], final_h_1[mask_ligand_1]
        

        final_ligand_v = self.v_inference(final_ligand_h)

        preds = {
            'pred_ligand_pos': final_ligand_pos,
            'pred_ligand_v': final_ligand_v,
            # 'final_h': final_h,
            'final_h_1': final_h_1,
            'final_h_2': final_h_2,
            'final_ligand_h': final_ligand_h
        }
        
        # print('return_all:', return_all) False
        # if return_all:
        #     final_all_pos, final_all_h = outputs['all_x'], outputs['all_h']
        #     final_all_ligand_pos = [pos[mask_ligand] for pos in final_all_pos]
        #     final_all_ligand_v = [self.v_inference(h[mask_ligand]) for h in final_all_h]
        #     preds.update({
        #         'layer_pred_ligand_pos': final_all_ligand_pos,
        #         'layer_pred_ligand_v': final_all_ligand_v
        #     })
        return preds


    # atom type diffusion process
    def q_v_pred_one_timestep(self, log_vt_1, t, batch):
        # q(vt | vt-1)
        log_alpha_t = extract(self.log_alphas_v, t, batch)
        log_1_min_alpha_t = extract(self.log_one_minus_alphas_v, t, batch)

        # alpha_t * vt + (1 - alpha_t) 1 / K
        log_probs = log_add_exp(
            log_vt_1 + log_alpha_t,
            log_1_min_alpha_t - np.log(self.num_classes)
        )
        return log_probs

    def q_v_pred(self, log_v0, t, batch):
        # compute q(vt | v0)
        log_cumprod_alpha_t = extract(self.log_alphas_cumprod_v, t, batch)
        log_1_min_cumprod_alpha = extract(self.log_one_minus_alphas_cumprod_v, t, batch)

        log_probs = log_add_exp(
            log_v0 + log_cumprod_alpha_t,
            log_1_min_cumprod_alpha - np.log(self.num_classes)
        )
        return log_probs

    def q_v_sample(self, log_v0, t, batch):
        log_qvt_v0 = self.q_v_pred(log_v0, t, batch)
        sample_index = log_sample_categorical(log_qvt_v0)
        log_sample = index_to_log_onehot(sample_index, self.num_classes)
        return sample_index, log_sample

    # atom type generative process
    def q_v_posterior(self, log_v0, log_vt, t, batch):
        # q(vt-1 | vt, v0) = q(vt | vt-1, x0) * q(vt-1 | x0) / q(vt | x0)
        t_minus_1 = t - 1
        # Remove negative values, will not be used anyway for final decoder
        t_minus_1 = torch.where(t_minus_1 < 0, torch.zeros_like(t_minus_1), t_minus_1)
        log_qvt1_v0 = self.q_v_pred(log_v0, t_minus_1, batch)
        unnormed_logprobs = log_qvt1_v0 + self.q_v_pred_one_timestep(log_vt, t, batch)
        log_vt1_given_vt_v0 = unnormed_logprobs - torch.logsumexp(unnormed_logprobs, dim=-1, keepdim=True)
        return log_vt1_given_vt_v0

    def kl_v_prior(self, log_x_start, batch):
        num_graphs = batch.max().item() + 1
        log_qxT_prob = self.q_v_pred(log_x_start, t=[self.num_timesteps - 1] * num_graphs, batch=batch)
        log_half_prob = -torch.log(self.num_classes * torch.ones_like(log_qxT_prob))
        kl_prior = categorical_kl(log_qxT_prob, log_half_prob)
        kl_prior = scatter_mean(kl_prior, batch, dim=0)
        return kl_prior

    def _predict_x0_from_eps(self, xt, eps, t, batch):
        pos0_from_e = extract(self.sqrt_recip_alphas_cumprod, t, batch) * xt - \
                      extract(self.sqrt_recipm1_alphas_cumprod, t, batch) * eps
        return pos0_from_e

    def q_pos_posterior(self, x0, xt, t, batch):
        # Compute the mean and variance of the diffusion posterior q(x_{t-1} | x_t, x_0)
        pos_model_mean = extract(self.posterior_mean_c0_coef, t, batch) * x0 + \
                         extract(self.posterior_mean_ct_coef, t, batch) * xt
        return pos_model_mean

    def kl_pos_prior(self, pos0, batch):
        num_graphs = batch.max().item() + 1
        a_pos = extract(self.alphas_cumprod, [self.num_timesteps - 1] * num_graphs, batch)  # (num_ligand_atoms, 1)
        pos_model_mean = a_pos.sqrt() * pos0
        pos_log_variance = torch.log((1.0 - a_pos).sqrt())
        kl_prior = normal_kl(torch.zeros_like(pos_model_mean), torch.zeros_like(pos_log_variance),
                             pos_model_mean, pos_log_variance)
        kl_prior = scatter_mean(kl_prior, batch, dim=0)
        return kl_prior

    def sample_time(self, num_graphs, device, method):
        if method == 'importance':
            if not (self.Lt_count > 10).all():
                return self.sample_time(num_graphs, device, method='symmetric')

            Lt_sqrt = torch.sqrt(self.Lt_history + 1e-10) + 0.0001
            Lt_sqrt[0] = Lt_sqrt[1]  # Overwrite decoder term with L1.
            pt_all = Lt_sqrt / Lt_sqrt.sum()

            time_step = torch.multinomial(pt_all, num_samples=num_graphs, replacement=True)
            pt = pt_all.gather(dim=0, index=time_step)
            return time_step, pt

        elif method == 'symmetric':
            time_step = torch.randint(
                0, self.num_timesteps, size=(num_graphs // 2 + 1,), device=device)
            time_step = torch.cat(
                [time_step, self.num_timesteps - time_step - 1], dim=0)[:num_graphs]
            pt = torch.ones_like(time_step).float() / self.num_timesteps
            return time_step, pt

        else:
            raise ValueError

    def compute_pos_Lt(self, pos_model_mean, x0, xt, t, batch):
        # fixed pos variance
        pos_log_variance = extract(self.posterior_logvar, t, batch)
        pos_true_mean = self.q_pos_posterior(x0=x0, xt=xt, t=t, batch=batch)
        kl_pos = normal_kl(pos_true_mean, pos_log_variance, pos_model_mean, pos_log_variance)
        kl_pos = kl_pos / np.log(2.)

        decoder_nll_pos = -log_normal(x0, means=pos_model_mean, log_scales=0.5 * pos_log_variance)
        assert kl_pos.shape == decoder_nll_pos.shape
        mask = (t == 0).float()[batch]
        loss_pos = scatter_mean(mask * decoder_nll_pos + (1. - mask) * kl_pos, batch, dim=0)
        return loss_pos

    def compute_v_Lt(self, log_v_model_prob, log_v0, log_v_true_prob, t, batch):
        kl_v = categorical_kl(log_v_true_prob, log_v_model_prob)  # [num_atoms, ]
        decoder_nll_v = -log_categorical(log_v0, log_v_model_prob)  # L0
        assert kl_v.shape == decoder_nll_v.shape
        mask = (t == 0).float()[batch]
        loss_v = scatter_mean(mask * decoder_nll_v + (1. - mask) * kl_v, batch, dim=0)
        return loss_v

    def get_diffusion_loss(
            self, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand, time_step=None
    ):
        num_graphs = batch_protein.max().item() + 1
        protein_pos, ligand_pos, _ = center_pos(
            protein_pos, ligand_pos, batch_protein, batch_ligand, mode=self.center_pos_mode)

        # 1. sample noise levels
        if time_step is None:
            time_step, pt = self.sample_time(num_graphs, protein_pos.device, self.sample_time_method)
        else:
            pt = torch.ones_like(time_step).float() / self.num_timesteps
        a = self.alphas_cumprod.index_select(0, time_step)  # (num_graphs, )

        # 2. perturb pos and v
        a_pos = a[batch_ligand].unsqueeze(-1)  # (num_ligand_atoms, 1)
        pos_noise = torch.zeros_like(ligand_pos)
        pos_noise.normal_()
        # Xt = a.sqrt() * X0 + (1-a).sqrt() * eps
        ligand_pos_perturbed = a_pos.sqrt() * ligand_pos + (1.0 - a_pos).sqrt() * pos_noise  # pos_noise * std
        # Vt = a * V0 + (1-a) / K
        log_ligand_v0 = index_to_log_onehot(ligand_v, self.num_classes)
        ligand_v_perturbed, log_ligand_vt = self.q_v_sample(log_ligand_v0, time_step, batch_ligand)

        # 3. forward-pass NN, feed perturbed pos and v, output noise
        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos_perturbed,
            init_ligand_v=ligand_v_perturbed,
            batch_ligand=batch_ligand,
            time_step=time_step
        )

        pred_ligand_pos, pred_ligand_v = preds['pred_ligand_pos'], preds['pred_ligand_v']
        pred_pos_noise = pred_ligand_pos - ligand_pos_perturbed
        # atom position
        if self.model_mean_type == 'noise':
            pos0_from_e = self._predict_x0_from_eps(
                xt=ligand_pos_perturbed, eps=pred_pos_noise, t=time_step, batch=batch_ligand)
            pos_model_mean = self.q_pos_posterior(
                x0=pos0_from_e, xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        elif self.model_mean_type == 'C0':
            pos_model_mean = self.q_pos_posterior(
                x0=pred_ligand_pos, xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        else:
            raise ValueError

        # atom pos loss
        if self.model_mean_type == 'C0':
            target, pred = ligand_pos, pred_ligand_pos
        elif self.model_mean_type == 'noise':
            target, pred = pos_noise, pred_pos_noise
        else:
            raise ValueError
        loss_pos = scatter_mean(((pred - target) ** 2).sum(-1), batch_ligand, dim=0)
        loss_pos = torch.mean(loss_pos)

        # atom type loss
        log_ligand_v_recon = F.log_softmax(pred_ligand_v, dim=-1)
        log_v_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_vt, time_step, batch_ligand)
        log_v_true_prob = self.q_v_posterior(log_ligand_v0, log_ligand_vt, time_step, batch_ligand)
        kl_v = self.compute_v_Lt(log_v_model_prob=log_v_model_prob, log_v0=log_ligand_v0,
                                 log_v_true_prob=log_v_true_prob, t=time_step, batch=batch_ligand)
        loss_v = torch.mean(kl_v)
        loss = loss_pos + loss_v * self.loss_v_weight

        return {
            'loss_pos': loss_pos,
            'loss_v': loss_v,
            'loss': loss,
            'x0': ligand_pos,
            'pred_ligand_pos': pred_ligand_pos,
            'pred_ligand_v': pred_ligand_v,
            'pred_pos_noise': pred_pos_noise,
            'ligand_v_recon': F.softmax(pred_ligand_v, dim=-1)
        }

    @torch.no_grad()
    def likelihood_estimation(
            self, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand, time_step
    ):
        protein_pos, ligand_pos, _ = center_pos(
            protein_pos, ligand_pos, batch_protein, batch_ligand, mode='protein')
        assert (time_step == self.num_timesteps).all() or (time_step < self.num_timesteps).all()
        if (time_step == self.num_timesteps).all():
            kl_pos_prior = self.kl_pos_prior(ligand_pos, batch_ligand)
            log_ligand_v0 = index_to_log_onehot(batch_ligand, self.num_classes)
            kl_v_prior = self.kl_v_prior(log_ligand_v0, batch_ligand)
            return kl_pos_prior, kl_v_prior

        # perturb pos and v
        a = self.alphas_cumprod.index_select(0, time_step)  # (num_graphs, )
        a_pos = a[batch_ligand].unsqueeze(-1)  # (num_ligand_atoms, 1)
        pos_noise = torch.zeros_like(ligand_pos)
        pos_noise.normal_()
        # Xt = a.sqrt() * X0 + (1-a).sqrt() * eps
        ligand_pos_perturbed = a_pos.sqrt() * ligand_pos + (1.0 - a_pos).sqrt() * pos_noise  # pos_noise * std
        # Vt = a * V0 + (1-a) / K
        log_ligand_v0 = index_to_log_onehot(ligand_v, self.num_classes)
        ligand_v_perturbed, log_ligand_vt = self.q_v_sample(log_ligand_v0, time_step, batch_ligand)

        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos_perturbed,
            init_ligand_v=ligand_v_perturbed,
            batch_ligand=batch_ligand,
            time_step=time_step
        )

        pred_ligand_pos, pred_ligand_v = preds['pred_ligand_pos'], preds['pred_ligand_v']
        if self.model_mean_type == 'C0':
            pos_model_mean = self.q_pos_posterior(
                x0=pred_ligand_pos, xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        else:
            raise ValueError

        # atom type
        log_ligand_v_recon = F.log_softmax(pred_ligand_v, dim=-1)
        log_v_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_vt, time_step, batch_ligand)
        log_v_true_prob = self.q_v_posterior(log_ligand_v0, log_ligand_vt, time_step, batch_ligand)

        # t = [T-1, ... , 0]
        kl_pos = self.compute_pos_Lt(pos_model_mean=pos_model_mean, x0=ligand_pos,
                                     xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        kl_v = self.compute_v_Lt(log_v_model_prob=log_v_model_prob, log_v0=log_ligand_v0,
                                 log_v_true_prob=log_v_true_prob, t=time_step, batch=batch_ligand)
        return kl_pos, kl_v

    @torch.no_grad()
    def fetch_embedding(self, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand):
        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos,
            init_ligand_v=ligand_v,
            batch_ligand=batch_ligand,
            fix_x=True
        )
        return preds

    @torch.no_grad()
    def sample_diffusion(self, protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=None, center_pos_mode=None, pos_only=False):

        if num_steps is None:
            num_steps = self.num_timesteps
        num_graphs = batch_protein.max().item() + 1

        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)

        pos_traj, v_traj = [], []
        v0_pred_traj, vt_pred_traj = [], []
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        # time sequence
        time_seq = list(reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))
        for i in tqdm(time_seq, desc='sampling', total=len(time_seq)):
            t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=protein_pos.device)
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,

                init_ligand_pos=ligand_pos,
                init_ligand_v=ligand_v,
                batch_ligand=batch_ligand,
                time_step=t
            )
            # Compute posterior mean and variance
            if self.model_mean_type == 'noise':
                pred_pos_noise = preds['pred_ligand_pos'] - ligand_pos
                pos0_from_e = self._predict_x0_from_eps(xt=ligand_pos, eps=pred_pos_noise, t=t, batch=batch_ligand)
                v0_from_e = preds['pred_ligand_v']
            elif self.model_mean_type == 'C0':
                pos0_from_e = preds['pred_ligand_pos']
                v0_from_e = preds['pred_ligand_v']
            else:
                raise ValueError

            pos_model_mean = self.q_pos_posterior(x0=pos0_from_e, xt=ligand_pos, t=t, batch=batch_ligand)
            pos_log_variance = extract(self.posterior_logvar, t, batch_ligand)
            # no noise when t == 0
            nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)
            ligand_pos_next = pos_model_mean + nonzero_mask * (0.5 * pos_log_variance).exp() * torch.randn_like(
                ligand_pos)
            ligand_pos = ligand_pos_next

            if not pos_only:
                log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
                log_ligand_v = index_to_log_onehot(ligand_v, self.num_classes)
                log_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_v, t, batch_ligand)
                ligand_v_next = log_sample_categorical(log_model_prob)

                v0_pred_traj.append(log_ligand_v_recon.clone().cpu())
                vt_pred_traj.append(log_model_prob.clone().cpu())
                ligand_v = ligand_v_next

            ori_ligand_pos = ligand_pos + offset[batch_ligand]
            pos_traj.append(ori_ligand_pos.clone().cpu())
            v_traj.append(ligand_v.clone().cpu())

        ligand_pos = ligand_pos + offset[batch_ligand]
        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'v0_traj': v0_pred_traj,
            'vt_traj': vt_pred_traj
        }

    @torch.no_grad()
    def compose_sample_diffusion(self, 
                                 protein_pos_1, protein_v_1, batch_protein_1,
                                 protein_pos_2, protein_v_2, batch_protein_2,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=None, center_pos_mode=None, pos_only=False, start_t=None,
                         compose_policy=None):

        if compose_policy is None:
            compose_policy = getattr(self, 'compose_policy', None)

        if num_steps is None:
            num_steps = self.num_timesteps

        num_graphs_1 = batch_protein_1.max().item() + 1
        num_graphs_2 = batch_protein_2.max().item() + 1
        assert num_graphs_1 == num_graphs_2
        num_graphs = num_graphs_1

        # protein_pos, init_ligand_pos, offset = center_pos(
        #     protein_pos, init_ligand_pos, batch_protein_1, batch_ligand, mode=center_pos_mode)
        protein_pos_1, protein_pos_2, init_ligand_pos, offset = center_pos_compose(
            protein_pos_1, protein_pos_2, 
            init_ligand_pos, 
            batch_protein_1, batch_protein_2, 
            batch_ligand, mode=center_pos_mode)
        # protein_pos_1, init_ligand_pos_1, offset_1 = center_pos(
        #     protein_pos_1, init_ligand_pos, batch_protein_1, batch_ligand, mode=center_pos_mode)
        # protein_pos_2, init_ligand_pos_2, offset_2 = center_pos(
        #     protein_pos_2, init_ligand_pos, batch_protein_2, batch_ligand, mode=center_pos_mode)

        pos_traj, v_traj = [], []
        v0_pred_traj, vt_pred_traj = [], []
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        # ligand_pos_1 = init_ligand_pos_1
        # ligand_pos_2 = init_ligand_pos_2
        # ligand_v = init_ligand_v
        
        # time sequence
        if start_t is not None:
            start_t = max(0, min(int(start_t), self.num_timesteps - 1))
            time_seq = list(reversed(range(0, start_t + 1)))
        else:
            time_seq = list(reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))
        for i in tqdm(time_seq, desc='sampling', total=len(time_seq)):
            t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=protein_pos_1.device)
            t_value = float(i) / float(max(self.num_timesteps - 1, 1))
            weight_a, weight_b = get_compose_weights(compose_policy, t_value)
            preds_1 = self(
                protein_pos=protein_pos_1,
                protein_v=protein_v_1,
                batch_protein=batch_protein_1,

                init_ligand_pos=ligand_pos,
                init_ligand_v=ligand_v,
                batch_ligand=batch_ligand,
                time_step=t
            )
            preds_2 = self(
                protein_pos=protein_pos_2,
                protein_v=protein_v_2,
                batch_protein=batch_protein_2,

                init_ligand_pos=ligand_pos,
                init_ligand_v=ligand_v,
                batch_ligand=batch_ligand,
                time_step=t
            )
            # Compute posterior mean and variance
            if self.model_mean_type == 'noise':
                raise ValueError
                # pred_pos_noise = preds['pred_ligand_pos'] - ligand_pos
                # pos0_from_e = self._predict_x0_from_eps(xt=ligand_pos, eps=pred_pos_noise, t=t, batch=batch_ligand)
                # v0_from_e = preds['pred_ligand_v']
            elif self.model_mean_type == 'C0':
                pos0_from_e_1 = preds_1['pred_ligand_pos']
                v0_from_e_1 = preds_1['pred_ligand_v']
                pos0_from_e_2 = preds_2['pred_ligand_pos']
                v0_from_e_2 = preds_2['pred_ligand_v']
            else:
                raise ValueError
            
            pos0_from_e = weight_a * pos0_from_e_1 + weight_b * pos0_from_e_2
            pos_model_mean = self.q_pos_posterior(x0=pos0_from_e, xt=ligand_pos, t=t, batch=batch_ligand)

            pos_log_variance = extract(self.posterior_logvar, t, batch_ligand)
            # no noise when t == 0
            nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)
            ligand_pos_next = pos_model_mean + nonzero_mask * (0.5 * pos_log_variance).exp() * torch.randn_like(
                ligand_pos)
            ligand_pos = ligand_pos_next

            if not pos_only:
                logp1 = F.log_softmax(v0_from_e_1, dim=-1)
                logp2 = F.log_softmax(v0_from_e_2, dim=-1)
                log_ligand_v_recon = weight_a * logp1 + weight_b * logp2
                log_ligand_v_recon = log_ligand_v_recon - torch.logsumexp(
                    log_ligand_v_recon, dim=-1, keepdim=True
                )

                log_ligand_v = index_to_log_onehot(ligand_v, self.num_classes)
                log_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_v, t, batch_ligand)
                ligand_v_next = log_sample_categorical(log_model_prob)

                v0_pred_traj.append(log_ligand_v_recon.clone().cpu())
                vt_pred_traj.append(log_model_prob.clone().cpu())
                ligand_v = ligand_v_next

            ori_ligand_pos = ligand_pos + offset[batch_ligand]
            pos_traj.append(ori_ligand_pos.clone().cpu())
            v_traj.append(ligand_v.clone().cpu())

        ligand_pos = ligand_pos + offset[batch_ligand]
        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'v0_traj': v0_pred_traj,
            'vt_traj': vt_pred_traj
        }

    def sman_compose_sample_diffusion(self,
                                      protein_pos_1, protein_v_1, batch_protein_1,
                                      protein_pos_2, protein_v_2, batch_protein_2,
                                      init_ligand_pos, init_ligand_v, batch_ligand,
                                      num_steps=None, center_pos_mode=None, pos_only=False, start_t=None,
                                      base_rotation_1=None, base_translation_1=None,
                                      sman_config=None):

        sman_config = sman_config or {}
        if num_steps is None:
            num_steps = self.num_timesteps

        num_graphs_1 = batch_protein_1.max().item() + 1
        num_graphs_2 = batch_protein_2.max().item() + 1
        assert num_graphs_1 == num_graphs_2
        num_graphs = num_graphs_1

        if base_rotation_1 is not None:
            protein_pos_1 = apply_rigid_transform(protein_pos_1, base_rotation_1, base_translation_1)

        protein_pos_1_base, protein_pos_2_base, init_ligand_pos, offset = center_pos_compose(
            protein_pos_1, protein_pos_2,
            init_ligand_pos,
            batch_protein_1, batch_protein_2,
            batch_ligand, mode=center_pos_mode)

        pos_traj, v_traj = [], []
        v0_pred_traj, vt_pred_traj = [], []
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v

        logs = {
            'prewarm_conflict': [],
            'authority': [],
            'lambda_state': [],
            'temporal_noise': [],
            'align': [],
            'fallbacks': [],
        }

        navigation_mode = str(sman_config.get('navigation_mode', 'authority'))
        anchor_lambda = float(sman_config.get('anchor_lambda', 0.5))
        tau0 = float(sman_config.get('tau0', 0.7))
        min_tau = float(sman_config.get('min_tau', 0.15))
        min_share = float(sman_config.get('min_share', 0.25))
        authority_max_delta = float(sman_config.get('authority_max_delta', 0.12))
        authority_power = float(sman_config.get('authority_power', 1.0))
        authority_smooth = float(sman_config.get('authority_smooth', 0.85))
        authority_blend_peak = float(sman_config.get('authority_blend_peak', 0.45))
        authority_blend_final = float(sman_config.get('authority_blend_final', 0.20))
        lambda_inertia = float(sman_config.get('lambda_inertia', 0.80))
        lambda_anchor_pull = float(sman_config.get('lambda_anchor_pull', 0.18))
        lambda_conflict_scale = float(sman_config.get('lambda_conflict_scale', 0.20))
        lambda_conflict_gate = float(sman_config.get('lambda_conflict_gate', 0.25))
        lambda_mix_strength = float(sman_config.get('lambda_mix_strength', 0.15))
        lambda_mix_floor = float(sman_config.get('lambda_mix_floor', 0.02))
        lambda_mix_conflict_boost = float(sman_config.get('lambda_mix_conflict_boost', 0.10))
        routing_log_interval = int(sman_config.get('routing_log_interval', 10))
        temporal_noise_enabled = bool(sman_config.get('temporal_noise_enabled', False))
        temporal_noise_scale = float(sman_config.get('temporal_noise_scale', 0.0))
        temporal_noise_early = float(sman_config.get('temporal_noise_early', 0.0))
        temporal_noise_mid = float(sman_config.get('temporal_noise_mid', 0.0))
        temporal_noise_late = float(sman_config.get('temporal_noise_late', 0.0))
        temporal_noise_clip = float(sman_config.get('temporal_noise_clip', 0.35))
        temporal_noise_use_xt = bool(sman_config.get('temporal_noise_use_xt', True))
        temporal_noise_seed = sman_config.get('temporal_noise_seed', None)
        temporal_noise_anchor_seed = sman_config.get('temporal_noise_anchor_seed', None)
        temporal_noise_anchor_early = float(sman_config.get('temporal_noise_anchor_early', sman_config.get('temporal_noise_anchor_weight', 0.0)))
        temporal_noise_anchor_mid = float(sman_config.get('temporal_noise_anchor_mid', sman_config.get('temporal_noise_anchor_weight', 0.0)))
        temporal_noise_anchor_late = float(sman_config.get('temporal_noise_anchor_late', sman_config.get('temporal_noise_anchor_weight', 0.0)))
        temporal_noise_conflict_early = float(sman_config.get('temporal_noise_conflict_early', 0.0))
        temporal_noise_conflict_mid = float(sman_config.get('temporal_noise_conflict_mid', 0.0))
        temporal_noise_conflict_late = float(sman_config.get('temporal_noise_conflict_late', 0.0))
        temporal_noise_conflict_gain = float(sman_config.get('temporal_noise_conflict_gain', 0.0))
        temporal_noise_conflict_floor = float(sman_config.get('temporal_noise_conflict_floor', 1.0))
        if temporal_noise_enabled and isinstance(temporal_noise_seed, torch.Tensor):
            temporal_noise_seed = temporal_noise_seed.to(device=protein_pos_1_base.device, dtype=protein_pos_1_base.dtype)
            seed_norm = torch.clamp(temporal_noise_seed.norm(p=2, dim=-1, keepdim=True).mean(), min=1e-6)
            temporal_noise_seed = temporal_noise_seed / seed_norm
            if isinstance(temporal_noise_anchor_seed, torch.Tensor):
                temporal_noise_anchor_seed = temporal_noise_anchor_seed.to(device=protein_pos_1_base.device, dtype=protein_pos_1_base.dtype)
                anchor_seed_norm = torch.clamp(temporal_noise_anchor_seed.norm(p=2, dim=-1, keepdim=True).mean(), min=1e-6)
                temporal_noise_anchor_seed = temporal_noise_anchor_seed / anchor_seed_norm
        else:
            temporal_noise_enabled = False
            temporal_noise_seed = None
            temporal_noise_anchor_seed = None
        consensus_steps = int(sman_config.get('consensus_steps', 3))
        consensus_lr = float(sman_config.get('consensus_lr', 5e-3))
        consensus_noise_scale = float(sman_config.get('consensus_noise_scale', 0.0))
        consensus_grad_clip = float(sman_config.get('consensus_grad_clip', 5.0))
        consensus_reg_weight = float(sman_config.get('consensus_reg_weight', 0.15))
        consensus_max_rel_drift = float(sman_config.get('consensus_max_rel_drift', 0.05))
        consensus_accept_only_if_improved = bool(sman_config.get('consensus_accept_only_if_improved', True))
        pose_interval = int(sman_config.get('pose_interval', 25))
        pose_steps = int(sman_config.get('pose_steps', 1))
        pose_lr = float(sman_config.get('pose_lr', 3e-4))
        pose_grad_clip = float(sman_config.get('pose_grad_clip', 5.0))
        pose_max_rot = float(sman_config.get('pose_max_rot', 0.03))
        pose_max_trans = float(sman_config.get('pose_max_trans', 0.08))
        pose_reg_weight = float(sman_config.get('pose_reg_weight', 0.30))
        pose_stop_frac = float(sman_config.get('pose_stop_frac', 0.40))
        pose_accept_only_if_improved = bool(sman_config.get('pose_accept_only_if_improved', True))
        pose_rotation_enabled = bool(sman_config.get('pose_rotation_enabled', False))

        device = protein_pos_1_base.device
        dtype = protein_pos_1_base.dtype
        residual_rotvec = nn.Parameter(torch.zeros(3, device=device, dtype=dtype), requires_grad=True)
        residual_shift = nn.Parameter(torch.zeros(3, device=device, dtype=dtype), requires_grad=True)
        pose_params = [residual_shift] if not pose_rotation_enabled else [residual_rotvec, residual_shift]
        pose_optimizer = torch.optim.Adam(pose_params, lr=pose_lr)

        if start_t is not None:
            start_t = max(0, min(int(start_t), self.num_timesteps - 1))
            time_seq = list(reversed(range(0, start_t + 1)))
        else:
            time_seq = list(reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))

        def get_pose_adjusted_protein_1():
            residual_rotation = rotvec_to_matrix(residual_rotvec) if pose_rotation_enabled else None
            return apply_rigid_transform(protein_pos_1_base, residual_rotation, residual_shift)

        def forward_pair(current_ligand_pos, current_ligand_v, time_tensor, require_grad=False):
            grad_context = torch.enable_grad() if require_grad else torch.no_grad()
            with grad_context:
                moved_protein_pos_1 = get_pose_adjusted_protein_1()
                preds_1 = self(
                    protein_pos=moved_protein_pos_1,
                    protein_v=protein_v_1,
                    batch_protein=batch_protein_1,
                    init_ligand_pos=current_ligand_pos,
                    init_ligand_v=current_ligand_v,
                    batch_ligand=batch_ligand,
                    time_step=time_tensor,
                )
                preds_2 = self(
                    protein_pos=protein_pos_2_base,
                    protein_v=protein_v_2,
                    batch_protein=batch_protein_2,
                    init_ligand_pos=current_ligand_pos,
                    init_ligand_v=current_ligand_v,
                    batch_ligand=batch_ligand,
                    time_step=time_tensor,
                )
            return preds_1, preds_2

        def temporal_noise_basis(progress_value):
            early = math.exp(-((progress_value - 0.18) / 0.20) ** 2)
            mid = math.exp(-((progress_value - 0.52) / 0.18) ** 2)
            late = math.exp(-((progress_value - 0.84) / 0.16) ** 2)
            return early, mid, late

        prev_weight_a = torch.tensor(anchor_lambda, device=device, dtype=dtype)
        previous_conflict_seed = None
        previous_conflict_strength = 0.0
        conflict_strength_ema = None
        model_requires_grad = [param.requires_grad for param in self.parameters()]
        for param in self.parameters():
            param.requires_grad_(False)
        try:
            if consensus_steps > 0 and time_seq:
                # [SMAN Module 1] Latent Consensus Anchor Optimization
                t_anchor = torch.full(size=(num_graphs,), fill_value=time_seq[0], dtype=torch.long, device=device)
                anchor_pos = ligand_pos.detach().clone()
                anchor_norm = torch.clamp(anchor_pos.norm(p=2), min=1e-8)
                consensus_pos = nn.Parameter(anchor_pos.clone(), requires_grad=True)
                consensus_optimizer = torch.optim.Adam([consensus_pos], lr=consensus_lr)
                prev_conflict = None
                for warm_idx in range(consensus_steps):
                    prev_state = consensus_pos.detach().clone()
                    consensus_optimizer.zero_grad()
                    preds_1, preds_2 = forward_pair(consensus_pos, ligand_v, t_anchor, require_grad=True)
                    score_1 = preds_1['pred_ligand_pos'] - consensus_pos
                    score_2 = preds_2['pred_ligand_pos'] - consensus_pos
                    conflict_core = 1.0 - mean_graph_cosine(score_1, score_2, batch_ligand)
                    anchor_reg = consensus_reg_weight * F.mse_loss(consensus_pos, anchor_pos)
                    conflict_loss = conflict_core + anchor_reg
                    if not torch.isfinite(conflict_loss):
                        logs['fallbacks'].append({'stage': 'consensus', 'reason': 'non_finite_loss', 'step': warm_idx})
                        break
                    conflict_before = float(conflict_loss.detach().cpu())
                    conflict_loss.backward()
                    torch.nn.utils.clip_grad_norm_([consensus_pos], consensus_grad_clip)
                    consensus_optimizer.step()
                    accepted = True
                    with torch.no_grad():
                        if consensus_noise_scale > 0:
                            consensus_pos.add_(consensus_noise_scale * torch.randn_like(consensus_pos))
                        drift = consensus_pos - anchor_pos
                        max_drift = consensus_max_rel_drift * anchor_norm
                        drift_norm = drift.norm(p=2)
                        if drift_norm > max_drift:
                            consensus_pos.copy_(anchor_pos + drift * (max_drift / torch.clamp(drift_norm, min=1e-8)))
                        eval_preds_1, eval_preds_2 = forward_pair(consensus_pos, ligand_v, t_anchor, require_grad=False)
                        eval_score_1 = eval_preds_1['pred_ligand_pos'] - consensus_pos
                        eval_score_2 = eval_preds_2['pred_ligand_pos'] - consensus_pos
                        eval_conflict = (1.0 - mean_graph_cosine(eval_score_1, eval_score_2, batch_ligand)) +                             consensus_reg_weight * F.mse_loss(consensus_pos, anchor_pos)
                        conflict_value = float(eval_conflict.detach().cpu())
                        if (not torch.isfinite(eval_conflict)) or (consensus_accept_only_if_improved and prev_conflict is not None and conflict_value > prev_conflict + 1e-6):
                            consensus_pos.copy_(prev_state)
                            conflict_value = prev_conflict if prev_conflict is not None else conflict_before
                            accepted = False
                            logs['fallbacks'].append({'stage': 'consensus', 'reason': 'revert', 'step': warm_idx})
                    logs['prewarm_conflict'].append(conflict_value)
                    print(f"[SMAN Module 1] warmup_step={warm_idx + 1}/{consensus_steps} conflict={conflict_value:.6f} accepted={accepted}")
                    if not accepted:
                        break
                    prev_conflict = conflict_value
                ligand_pos = consensus_pos.detach()

            for step_idx, i in enumerate(tqdm(time_seq, desc='sman_sampling', total=len(time_seq))):
                t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=device)
                ligand_pos_input = ligand_pos
                temporal_amp = 0.0
                if temporal_noise_enabled and temporal_noise_seed is not None:
                    progress_now = 1.0 - (float(i) / float(max(self.num_timesteps - 1, 1)))
                    basis_early, basis_mid, basis_late = temporal_noise_basis(progress_now)
                    temporal_amp = temporal_noise_scale * (
                        temporal_noise_early * basis_early
                        + temporal_noise_mid * basis_mid
                        + temporal_noise_late * basis_late
                    )
                    if abs(temporal_amp) > 1e-8:
                        temporal_seed_now = temporal_noise_seed
                        anchor_mix = 0.0
                        conflict_mix = 0.0
                        conflict_gate = 1.0
                        if temporal_noise_anchor_seed is not None:
                            anchor_mix = (
                                temporal_noise_anchor_early * basis_early
                                + temporal_noise_anchor_mid * basis_mid
                                + temporal_noise_anchor_late * basis_late
                            )
                            anchor_mix = float(max(0.0, min(1.0, anchor_mix)))
                            temporal_seed_now = (1.0 - anchor_mix) * temporal_noise_seed + anchor_mix * temporal_noise_anchor_seed
                        conflict_mix = (
                            temporal_noise_conflict_early * basis_early
                            + temporal_noise_conflict_mid * basis_mid
                            + temporal_noise_conflict_late * basis_late
                        )
                        conflict_mix = float(max(0.0, min(0.85, conflict_mix)))
                        if previous_conflict_seed is not None and conflict_strength_ema is not None and abs(temporal_noise_conflict_gain) > 1e-8:
                            normalized_conflict = previous_conflict_strength / max(conflict_strength_ema, 1e-6)
                            boost_term = max(0.0, math.tanh(normalized_conflict - 1.0))
                            conflict_gate = float(max(1.0, min(1.35, temporal_noise_conflict_floor + temporal_noise_conflict_gain * boost_term)))
                        conflict_mix = min(0.85, conflict_mix * conflict_gate)
                        if previous_conflict_seed is not None and conflict_mix > 1e-8:
                            temporal_seed_now = (1.0 - conflict_mix) * temporal_seed_now + conflict_mix * previous_conflict_seed
                        temporal_seed_norm = torch.clamp(temporal_seed_now.norm(p=2, dim=-1, keepdim=True).mean(), min=1e-6)
                        temporal_seed_now = temporal_seed_now / temporal_seed_norm
                        temporal_delta = temporal_amp * temporal_seed_now
                        if temporal_noise_clip > 0:
                            delta_norm = torch.clamp(temporal_delta.norm(p=2, dim=-1, keepdim=True), min=1e-8)
                            temporal_delta = temporal_delta * torch.clamp(temporal_noise_clip / delta_norm, max=1.0)
                        ligand_pos_input = ligand_pos + temporal_delta
                    logs['temporal_noise'].append({
                        't': int(i), 'amp': float(temporal_amp), 'progress': float(progress_now),
                        'anchor_mix': anchor_mix if temporal_noise_anchor_seed is not None else 0.0,
                        'conflict_mix': conflict_mix if previous_conflict_seed is not None else 0.0,
                        'conflict_gate': float(conflict_gate),
                        'prev_conflict_strength': float(previous_conflict_strength),
                    })

                # [SMAN Module 3] Differentiable Pose Negotiation
                progress = 1.0 - (float(i) / float(max(self.num_timesteps - 1, 1)))
                if pose_interval > 0 and pose_steps > 0 and progress <= pose_stop_frac and (step_idx % pose_interval == 0):
                    last_align_loss = None
                    pose_accepted = False
                    for _ in range(pose_steps):
                        prev_rot = residual_rotvec.detach().clone()
                        prev_shift = residual_shift.detach().clone()
                        pose_optimizer.zero_grad()
                        preds_1, preds_2 = forward_pair(ligand_pos_input.detach(), ligand_v.detach(), t, require_grad=True)
                        align_base = F.mse_loss(preds_1['pred_ligand_pos'], preds_2['pred_ligand_pos'])
                        pose_reg = pose_reg_weight * (residual_shift.pow(2).mean())
                        if pose_rotation_enabled:
                            pose_reg = pose_reg + pose_reg_weight * residual_rotvec.pow(2).mean()
                        align_loss = align_base + pose_reg
                        if not torch.isfinite(align_loss):
                            logs['fallbacks'].append({'stage': 'pose', 'reason': 'non_finite_loss', 'step': int(i)})
                            break
                        align_before = float(align_loss.detach().cpu())
                        align_loss.backward()
                        clip_params = [residual_shift] if not pose_rotation_enabled else [residual_rotvec, residual_shift]
                        torch.nn.utils.clip_grad_norm_(clip_params, pose_grad_clip)
                        pose_optimizer.step()
                        with torch.no_grad():
                            if not pose_rotation_enabled:
                                residual_rotvec.zero_()
                            rot_norm = residual_rotvec.norm(p=2)
                            if pose_rotation_enabled and rot_norm > pose_max_rot:
                                residual_rotvec.mul_(pose_max_rot / torch.clamp(rot_norm, min=1e-8))
                            shift_norm = residual_shift.norm(p=2)
                            if shift_norm > pose_max_trans:
                                residual_shift.mul_(pose_max_trans / torch.clamp(shift_norm, min=1e-8))
                            eval_preds_1, eval_preds_2 = forward_pair(ligand_pos_input.detach(), ligand_v.detach(), t, require_grad=False)
                            eval_loss = F.mse_loss(eval_preds_1['pred_ligand_pos'], eval_preds_2['pred_ligand_pos'])
                            eval_loss = eval_loss + pose_reg_weight * residual_shift.pow(2).mean()
                            if pose_rotation_enabled:
                                eval_loss = eval_loss + pose_reg_weight * residual_rotvec.pow(2).mean()
                            improved = torch.isfinite(eval_loss) and float(eval_loss.detach().cpu()) < align_before - 1e-6
                            if pose_accept_only_if_improved and not improved:
                                residual_rotvec.copy_(prev_rot)
                                residual_shift.copy_(prev_shift)
                                logs['fallbacks'].append({'stage': 'pose', 'reason': 'revert', 'step': int(i)})
                                pose_accepted = False
                                last_align_loss = align_before
                            else:
                                pose_accepted = True
                                last_align_loss = float(eval_loss.detach().cpu())
                    if last_align_loss is not None:
                        logs['align'].append({
                            't': int(i),
                            'loss': last_align_loss,
                            'rot_norm': float(residual_rotvec.detach().norm(p=2).cpu()),
                            'shift_norm': float(residual_shift.detach().norm(p=2).cpu()),
                            'pose_accepted': bool(pose_accepted),
                        })
                        print(
                            f"[SMAN Module 3] t={i:04d} align_loss={last_align_loss:.6f} "
                            f"rot_norm={residual_rotvec.detach().norm(p=2).item():.4f} "
                            f"shift_norm={residual_shift.detach().norm(p=2).item():.4f} accepted={pose_accepted}"
                        )

                preds_1, preds_2 = forward_pair(ligand_pos_input, ligand_v, t, require_grad=False)
                if self.model_mean_type == 'noise':
                    raise ValueError
                elif self.model_mean_type == 'C0':
                    pos0_from_e_1 = preds_1['pred_ligand_pos']
                    v0_from_e_1 = preds_1['pred_ligand_v']
                    pos0_from_e_2 = preds_2['pred_ligand_pos']
                    v0_from_e_2 = preds_2['pred_ligand_v']
                else:
                    raise ValueError

                # [SMAN Module 2] Time-Aware Authority Routing
                score_1 = pos0_from_e_1 - ligand_pos
                score_2 = pos0_from_e_2 - ligand_pos
                base_weight_a_dyn, base_weight_b_dyn, base_route_stats = stable_authority_weights(
                    score_1, score_2, batch_ligand, i, self.num_timesteps,
                    tau0=tau0, min_tau=min_tau, min_share=min_share,
                    max_delta=authority_max_delta, authority_power=authority_power)
                if navigation_mode in ['lambda_manifold', 'lambda_residual']:
                    lambda_weight_a_dyn, lambda_weight_b_dyn, lambda_route_stats = lambda_manifold_weights(
                        score_1, score_2, batch_ligand, i, self.num_timesteps,
                        prev_lambda=prev_weight_a,
                        anchor_lambda=anchor_lambda,
                        tau0=tau0, min_tau=min_tau, min_share=min_share,
                        max_delta=authority_max_delta,
                        lambda_inertia=lambda_inertia,
                        anchor_pull=lambda_anchor_pull,
                        conflict_scale=lambda_conflict_scale,
                        conflict_gate=lambda_conflict_gate,
                    )
                    if navigation_mode == 'lambda_residual':
                        progress = float(base_route_stats['progress'])
                        conflict = float(lambda_route_stats.get('conflict', 0.0))
                        residual_mix = (
                            lambda_mix_floor
                            + lambda_mix_strength * progress * min(1.0, max(0.0, conflict))
                            + lambda_mix_conflict_boost * max(0.0, conflict - lambda_conflict_gate)
                        )
                        residual_mix = max(lambda_mix_floor, min(residual_mix, lambda_mix_strength))
                        weight_a_dyn = (1.0 - residual_mix) * base_weight_a_dyn + residual_mix * lambda_weight_a_dyn
                        weight_b_dyn = weight_a_dyn.new_tensor(1.0) - weight_a_dyn
                        route_stats = dict(base_route_stats)
                        route_stats['lambda_weight_a'] = float(lambda_weight_a_dyn.detach().cpu())
                        route_stats['lambda_weight_b'] = float(lambda_weight_b_dyn.detach().cpu())
                        route_stats['lambda_mix'] = float(residual_mix)
                        route_stats['conflict'] = float(lambda_route_stats.get('conflict', 0.0))
                        route_stats['normalized_gap'] = float(lambda_route_stats.get('normalized_gap', 0.0))
                    else:
                        weight_a_dyn, weight_b_dyn, route_stats = lambda_weight_a_dyn, lambda_weight_b_dyn, lambda_route_stats
                else:
                    weight_a_dyn, weight_b_dyn, route_stats = base_weight_a_dyn, base_weight_b_dyn, base_route_stats
                blend_beta = authority_blend_factor(route_stats['progress'], authority_blend_peak, authority_blend_final)
                anchor_weight = ligand_pos.new_tensor(anchor_lambda)
                weight_a_raw = (1.0 - blend_beta) * anchor_weight + blend_beta * weight_a_dyn
                weight_a = authority_smooth * prev_weight_a + (1.0 - authority_smooth) * weight_a_raw
                fallback_triggered = False
                if not torch.isfinite(weight_a):
                    weight_a = anchor_weight
                    fallback_triggered = True
                weight_a = torch.clamp(weight_a, min=min_share, max=1.0 - min_share)
                weight_b = weight_a.new_tensor(1.0) - weight_a
                prev_weight_a = weight_a.detach()
                logs['authority'].append({
                    't': int(i),
                    'w_a': float(weight_a.detach().cpu()),
                    'w_b': float(weight_b.detach().cpu()),
                    'norm_a': route_stats['norm_a'],
                    'norm_b': route_stats['norm_b'],
                    'tau': route_stats['tau'],
                    'authority_blend_beta': float(blend_beta),
                    'fallback_triggered': bool(fallback_triggered),
                })
                if navigation_mode in ['lambda_manifold', 'lambda_residual']:
                    logs['lambda_state'].append({
                        't': int(i),
                        'lambda_state': float(weight_a.detach().cpu()),
                        'conflict': float(route_stats.get('conflict', 0.0)),
                        'normalized_gap': float(route_stats.get('normalized_gap', 0.0)),
                    })
                if fallback_triggered:
                    logs['fallbacks'].append({'stage': 'authority', 'reason': 'non_finite_weight', 'step': int(i)})
                if step_idx % max(routing_log_interval, 1) == 0 or i == time_seq[-1]:
                    if navigation_mode in ['lambda_manifold', 'lambda_residual']:
                        print(
                            f"[SMAN2 Lambda] t={i:04d} tau={route_stats['tau']:.5f} beta={float(blend_beta):.4f} "
                            f"lambda={float(weight_a.detach().cpu()):.4f} conflict={float(route_stats.get('conflict', 0.0)):.4f} "
                            f"gap={float(route_stats.get('normalized_gap', 0.0)):.4f} mix={float(route_stats.get('lambda_mix', 1.0)):.3f} fallback={fallback_triggered}"
                        )
                    else:
                        print(
                            f"[SMAN Module 2] t={i:04d} tau={route_stats['tau']:.5f} beta={float(blend_beta):.4f} "
                            f"wA={float(weight_a.detach().cpu()):.4f} wB={float(weight_b.detach().cpu()):.4f} "
                            f"||SA||={route_stats['norm_a']:.4f} ||SB||={route_stats['norm_b']:.4f} noise={float(temporal_amp):.4f} fallback={fallback_triggered}"
                        )

                pos0_from_e = weight_a * pos0_from_e_1 + weight_b * pos0_from_e_2
                if not torch.isfinite(pos0_from_e).all():
                    pos0_from_e = 0.5 * pos0_from_e_1 + 0.5 * pos0_from_e_2
                    logs['fallbacks'].append({'stage': 'posterior', 'reason': 'non_finite_pos0', 'step': int(i)})
                conflict_seed = (pos0_from_e_1 - pos0_from_e_2).detach()
                if torch.isfinite(conflict_seed).all():
                    conflict_seed = conflict_seed - scatter_mean(conflict_seed, batch_ligand, dim=0)[batch_ligand]
                    conflict_norm = torch.clamp(conflict_seed.norm(p=2, dim=-1, keepdim=True).mean(), min=1e-6)
                    previous_conflict_seed = conflict_seed / conflict_norm
                    previous_conflict_strength = float(conflict_seed.norm(p=2, dim=-1).mean().detach().cpu())
                    if conflict_strength_ema is None:
                        conflict_strength_ema = previous_conflict_strength
                    else:
                        conflict_strength_ema = 0.85 * conflict_strength_ema + 0.15 * previous_conflict_strength
                else:
                    previous_conflict_seed = None
                    previous_conflict_strength = 0.0
                xt_for_posterior = ligand_pos_input if temporal_noise_use_xt else ligand_pos
                pos_model_mean = self.q_pos_posterior(x0=pos0_from_e, xt=xt_for_posterior, t=t, batch=batch_ligand)
                pos_log_variance = extract(self.posterior_logvar, t, batch_ligand)
                nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)
                ligand_pos_next = pos_model_mean + nonzero_mask * (0.5 * pos_log_variance).exp() * torch.randn_like(
                    ligand_pos)
                ligand_pos = ligand_pos_next.detach()

                if not pos_only:
                    logp1 = F.log_softmax(v0_from_e_1, dim=-1)
                    logp2 = F.log_softmax(v0_from_e_2, dim=-1)
                    log_ligand_v_recon = weight_a * logp1 + weight_b * logp2
                    log_ligand_v_recon = log_ligand_v_recon - torch.logsumexp(
                        log_ligand_v_recon, dim=-1, keepdim=True
                    )
                    log_ligand_v = index_to_log_onehot(ligand_v, self.num_classes)
                    log_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_v, t, batch_ligand)
                    ligand_v_next = log_sample_categorical(log_model_prob)
                    v0_pred_traj.append(log_ligand_v_recon.clone().cpu())
                    vt_pred_traj.append(log_model_prob.clone().cpu())
                    ligand_v = ligand_v_next.detach()

                del preds_1, preds_2, pos0_from_e_1, pos0_from_e_2, pos0_from_e
                if not pos_only:
                    del v0_from_e_1, v0_from_e_2, logp1, logp2, log_ligand_v_recon, log_ligand_v, log_model_prob, ligand_v_next
                if device.type == 'cuda' and (step_idx + 1) % max(routing_log_interval, 1) == 0:
                    torch.cuda.empty_cache()

                ori_ligand_pos = ligand_pos + offset[batch_ligand]
                pos_traj.append(ori_ligand_pos.clone().cpu())
                v_traj.append(ligand_v.clone().cpu())
        finally:
            for param, flag in zip(self.parameters(), model_requires_grad):
                param.requires_grad_(flag)

        ligand_pos = ligand_pos + offset[batch_ligand]
        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'v0_traj': v0_pred_traj,
            'vt_traj': vt_pred_traj,
            'sman_logs': logs,
        }

    @torch.no_grad()
    def deep_compose_sample_diffusion(self, 
                                 protein_pos_1, protein_v_1, batch_protein_1,
                                 protein_pos_2, protein_v_2, batch_protein_2,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=None, center_pos_mode=None, pos_only=False):

        if num_steps is None:
            num_steps = self.num_timesteps

        num_graphs_1 = batch_protein_1.max().item() + 1
        num_graphs_2 = batch_protein_2.max().item() + 1
        assert num_graphs_1 == num_graphs_2
        num_graphs = num_graphs_1

        # protein_pos, init_ligand_pos, offset = center_pos(
        #     protein_pos, init_ligand_pos, batch_protein_1, batch_ligand, mode=center_pos_mode)
        protein_pos_1, protein_pos_2, init_ligand_pos, offset = center_pos_compose(
            protein_pos_1, protein_pos_2, 
            init_ligand_pos, 
            batch_protein_1, batch_protein_2, 
            batch_ligand, mode=center_pos_mode)
        # protein_pos_1, init_ligand_pos_1, offset_1 = center_pos(
        #     protein_pos_1, init_ligand_pos, batch_protein_1, batch_ligand, mode=center_pos_mode)
        # protein_pos_2, init_ligand_pos_2, offset_2 = center_pos(
        #     protein_pos_2, init_ligand_pos, batch_protein_2, batch_ligand, mode=center_pos_mode)

        pos_traj, v_traj = [], []
        v0_pred_traj, vt_pred_traj = [], []
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        # ligand_pos_1 = init_ligand_pos_1
        # ligand_pos_2 = init_ligand_pos_2
        # ligand_v = init_ligand_v
        
        # time sequence
        time_seq = list(reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))
        for i in tqdm(time_seq, desc='sampling', total=len(time_seq)):
            t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=protein_pos_1.device)
            assert isinstance(self, ScorePosNet3D)
            preds = self.forward_deep_compose(
                protein_pos_1=protein_pos_1,
                protein_v_1=protein_v_1,
                batch_protein_1=batch_protein_1,

                protein_pos_2=protein_pos_2,
                protein_v_2=protein_v_2,
                batch_protein_2=batch_protein_2,

                init_ligand_pos=ligand_pos,
                init_ligand_v=ligand_v,
                batch_ligand=batch_ligand,
                time_step=t
            )
            
            # Compute posterior mean and variance
            if self.model_mean_type == 'noise':
                raise ValueError
                # pred_pos_noise = preds['pred_ligand_pos'] - ligand_pos
                # pos0_from_e = self._predict_x0_from_eps(xt=ligand_pos, eps=pred_pos_noise, t=t, batch=batch_ligand)
                # v0_from_e = preds['pred_ligand_v']
            elif self.model_mean_type == 'C0':
                pos0_from_e = preds['pred_ligand_pos']
                v0_from_e = preds['pred_ligand_v']
            else:
                raise ValueError
            
            pos_model_mean = self.q_pos_posterior(x0=pos0_from_e, xt=ligand_pos, t=t, batch=batch_ligand)

            pos_log_variance = extract(self.posterior_logvar, t, batch_ligand)
            # no noise when t == 0
            nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)
            ligand_pos_next = pos_model_mean + nonzero_mask * (0.5 * pos_log_variance).exp() * torch.randn_like(
                ligand_pos)
            ligand_pos = ligand_pos_next

            if not pos_only:
                log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)

                log_ligand_v = index_to_log_onehot(ligand_v, self.num_classes)
                log_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_v, t, batch_ligand)
                ligand_v_next = log_sample_categorical(log_model_prob)

                v0_pred_traj.append(log_ligand_v_recon.clone().cpu())
                vt_pred_traj.append(log_model_prob.clone().cpu())
                ligand_v = ligand_v_next

            ori_ligand_pos = ligand_pos + offset[batch_ligand]
            pos_traj.append(ori_ligand_pos.clone().cpu())
            v_traj.append(ligand_v.clone().cpu())

        ligand_pos = ligand_pos + offset[batch_ligand]
        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'v0_traj': v0_pred_traj,
            'vt_traj': vt_pred_traj
        }


    @torch.no_grad()
    def sample_diffusion_inpaint(self, protein_pos, protein_v, batch_protein,
                                init_ligand_pos, init_ligand_v, batch_ligand, 
                                frag_pos, frag_v, batch_frag, ref_mask,
                                num_steps=None, center_pos_mode=None, pos_only=False):

        if num_steps is None:
            num_steps = self.num_timesteps
        num_graphs = batch_protein.max().item() + 1

        protein_pos, init_ligand_pos, frag_pos, offset = center_pos_inpaint(
            protein_pos, init_ligand_pos, frag_pos, batch_protein, batch_ligand, batch_frag, mode=center_pos_mode)

        pos_traj, v_traj = [], []
        v0_pred_traj, vt_pred_traj = [], []
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        # time sequence
        time_seq = list(reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))
        for i in tqdm(time_seq, desc='sampling', total=len(time_seq)):
            t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=protein_pos.device)
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,

                init_ligand_pos=ligand_pos,
                init_ligand_v=ligand_v,
                batch_ligand=batch_ligand,
                time_step=t
            )
            # Compute posterior mean and variance
            if self.model_mean_type == 'noise':
                pred_pos_noise = preds['pred_ligand_pos'] - ligand_pos
                pos0_from_e = self._predict_x0_from_eps(xt=ligand_pos, eps=pred_pos_noise, t=t, batch=batch_ligand)
                v0_from_e = preds['pred_ligand_v']
            elif self.model_mean_type == 'C0':
                pos0_from_e = preds['pred_ligand_pos']
                v0_from_e = preds['pred_ligand_v']
            else:
                raise ValueError
            
            pos0_from_e[ref_mask] = frag_pos
            
            pos_model_mean = self.q_pos_posterior(x0=pos0_from_e, xt=ligand_pos, t=t, batch=batch_ligand)
            pos_log_variance = extract(self.posterior_logvar, t, batch_ligand)
            # no noise when t == 0
            nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)
            ligand_pos_next = pos_model_mean + nonzero_mask * (0.5 * pos_log_variance).exp() * torch.randn_like(
                ligand_pos)
            ligand_pos = ligand_pos_next
            

            if not pos_only:
                log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
                log_ligand_v = index_to_log_onehot(ligand_v, self.num_classes)
                
                log_frag_v = index_to_log_onehot(frag_v, self.num_classes)
                
                
                log_ligand_v_recon[ref_mask] = log_frag_v

                log_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_v, t, batch_ligand)
                ligand_v_next = log_sample_categorical(log_model_prob)

                v0_pred_traj.append(log_ligand_v_recon.clone().cpu())
                vt_pred_traj.append(log_model_prob.clone().cpu())
                ligand_v = ligand_v_next

            ori_ligand_pos = ligand_pos + offset[batch_ligand]
            pos_traj.append(ori_ligand_pos.clone().cpu())
            v_traj.append(ligand_v.clone().cpu())

        ligand_pos = ligand_pos + offset[batch_ligand]
        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'v0_traj': v0_pred_traj,
            'vt_traj': vt_pred_traj
        }


def extract(coef, t, batch):
    out = coef[t][batch]
    return out.unsqueeze(-1)
