from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from functools import reduce

from ._actor_critic_base import ActorCriticBase
from erl.networks import MLP, EmpiricalNormalization

from erl.utils import parse_obs_cfg, parse_obs_tensors, apply_mask


class ActorCriticC1(ActorCriticBase):
    is_recurrent = False

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        num_critic_heads,
        actor_critic_cfg,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        state_dependent_std=False,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCriticC1.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()

        # get the observation dimensions
        self.obs_groups = obs_groups
        
        # [FIX START] Calculate observation dimensions from config
        obs_cfg = actor_critic_cfg["obs"]
        
        # Calculate Actor Obs Dim: self_obs + task_obs
        # Note: The Actor class flattens (num_feature * length) for embedding
        # But EmpiricalNormalization usually expects the raw feature dimension per step 
        # OR the total flattened dimension depending on implementation.
        # Assuming EmpiricalNormalization normalizes the *input dictionary leaves* or a *concatenated vector*.
        # However, this class seems to pass the whole 'obs' dict to Actor/Critic.
        # If EmpiricalNormalization is used, it likely needs to handle the dict or specific keys.
        # But standard RSL-RL implementation normalizes a flat vector.
        # Given Actor takes a dict, maybe normalization is skipped or applied to specific keys?
        # Let's assume we calculate the sum of features for the "standard" input size if it were flat.
        
        # Actually, looking at the code, 'actor_obs_normalizer' is initialized but NEVER USED 
        # in the Actor's forward pass or anywhere else in this provided snippet.
        # It might be used by the Runner before passing obs to the policy.
        # If so, we need the total dimension of the flattened observation vector the runner constructs.
        
        # Let's calculate total dimensions based on the config keys used by Actor/Critic
        # Actor uses: self_obs, task_obs
        num_actor_obs = (
            obs_cfg["self_obs"]["num_feature"] * obs_cfg["self_obs"]["length"] +
            obs_cfg["task_obs"]["num_feature"] * obs_cfg["task_obs"]["length"]
        )

        # Critic uses: self_obs, privileged_self_obs, task_obs, privileged_info
        num_critic_obs = (
            obs_cfg["self_obs"]["num_feature"] * obs_cfg["self_obs"]["length"] +
            obs_cfg["privileged_self_obs"]["num_feature"] * obs_cfg["privileged_self_obs"]["length"] +
            obs_cfg["task_obs"]["num_feature"] * obs_cfg["task_obs"]["length"] +
            obs_cfg["privileged_info"]["num_feature"] # privileged_info usually length 1 flattened
        )
        # [FIX END]

        self.state_dependent_std = state_dependent_std
        # actor
        if self.state_dependent_std:
            self.actor = Actor(cfg=actor_critic_cfg, output_dim=[2, num_actions])
        else:
            self.actor = Actor(cfg=actor_critic_cfg, output_dim=num_actions)
        
        # actor observation normalization
        self.actor_obs_normalization = actor_obs_normalization
        if actor_obs_normalization:
            # [FIX] Use calculated num_actor_obs
            self.actor_obs_normalizer = EmpiricalNormalization(num_actor_obs)
        else:
            self.actor_obs_normalizer = torch.nn.Identity()
        print(f"Actor: {self.actor}")

        # critic
        self.critic = Critic(cfg=actor_critic_cfg, num_critic_heads=num_critic_heads)
        # critic observation normalization
        self.critic_obs_normalization = critic_obs_normalization
        if critic_obs_normalization:
            # [FIX] Use calculated num_critic_obs
            self.critic_obs_normalizer = EmpiricalNormalization(num_critic_obs)
        else:
            self.critic_obs_normalizer = torch.nn.Identity()
        print(f"Critic: {self.critic}")

        

        # Action noise
        self.noise_std_type = noise_std_type
        if self.state_dependent_std:
            torch.nn.init.zeros_(self.actor.mlp_head[-2].weight[num_actions:])
            if self.noise_std_type == "scalar":
                torch.nn.init.constant_(self.actor.mlp_head[-2].bias[num_actions:], init_noise_std)
            elif self.noise_std_type == "log":
                torch.nn.init.constant_(
                    self.actor.mlp_head[-2].bias[num_actions:], torch.log(torch.tensor(init_noise_std + 1e-7))
                )
            else:
                raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        else:
            if self.noise_std_type == "scalar":
                self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
            elif self.noise_std_type == "log":
                self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
            else:
                raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        
        # Action distribution (populated in update_distribution)
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args(False)

        self.actor = torch.compile(self.actor)
        self.critic = torch.compile(self.critic)

class Actor(nn.Module):
    def __init__(self, cfg: dict, output_dim: int | tuple[int] | list[int]):
        super(Actor, self).__init__()

        self.obs_cfg = obs_cfg = cfg["obs"]
        self.obsT = obs_cfg["self_obs"]["length"]
        self.obsT_per_embedding = 1
        self.obsEmbedding_per_token = 4

        assert obs_cfg["task_obs"]["length"] == 1

        net = cfg["net"]["actor"]
        self.obs_encoder = ObsEmbed((obs_cfg["self_obs"]["num_feature"] + obs_cfg["task_obs"]["num_feature"]) * self.obsT_per_embedding, net["hidden_dim"] // self.obsEmbedding_per_token)
     
        self.obs_embedding_length = self.obsT // self.obsT_per_embedding
      
        self.obs_time_embedding = nn.Parameter(torch.zeros(32, net["hidden_dim"] // self.obsEmbedding_per_token))
       
        self.hidden_dim = net["hidden_dim"]
        self.transformer = Transformer(
            num_blocks=net["num_blocks"],
            hidden_dim=net["hidden_dim"],
            num_heads=net["num_heads"],
            ff_dim=net["hidden_dim"] * 2,
            # moe=True,
        )
        
        self.mlp_head = nn.Sequential(
            nn.Linear(net["hidden_dim"], net["hidden_dim"]),
            nn.SiLU(),
            nn.Linear(net["hidden_dim"], output_dim) if isinstance(output_dim, int) else \
                nn.Linear(net["hidden_dim"], reduce(lambda x, y: x * y, output_dim))
        )
        if not isinstance(output_dim, int): self.mlp_head.append(nn.Unflatten(dim=-1, unflattened_size=output_dim))

        # self.mlp_head_velocity = nn.Sequential(
        #     nn.Linear(net["hidden_dim"], net["hidden_dim"]),
        #     nn.SiLU(),
        #     nn.Linear(net["hidden_dim"], 5*3),
        # )
        
    def forward(self, obs):
        # obs["task_obs"], obs["task_next_obs"] = apply_mask(obs["task_obs"], obs["task_next_obs"], obs.get("mask", None))

        B, D = obs["self_obs"].shape[0], self.hidden_dim

        self_obs = obs["self_obs"].reshape(B, self.obs_embedding_length, -1)
        task_obs = obs["task_obs"].reshape(B, 1, -1).repeat(1, self.obs_embedding_length, 1)

        obs_embedding = self.obs_encoder(torch.cat([self_obs, task_obs], dim=-1))

        obs_embedding = obs_embedding + self.obs_time_embedding[-self.obs_embedding_length:, :].unsqueeze(0)
        obs_embedding = self.transformer(obs_embedding.reshape(B, -1, D))

        # self.velocity_loss = F.mse_loss(self.mlp_head_velocity(obs_embedding[:, -1, :]), obs["velocity_obs"])
        return self.mlp_head(obs_embedding[:, -1, :])
    
    # @property
    # def get_velocity_loss(self):
    #     return self.velocity_loss

    @property
    def get_moe_balance_loss(self):
        return self.transformer.get_moe_balance_loss()


class Critic(nn.Module):
    def __init__(self, cfg: dict, num_critic_heads: int):
        super(Critic, self).__init__()

        obs_cfg = cfg["obs"]
        self.obsT = obs_cfg["self_obs"]["length"]; self.obsTP = obs_cfg["privileged_self_obs"]["length"]
        self.obsT_per_embedding = 1
        self.obsEmbedding_per_token = 4

        assert obs_cfg["task_obs"]["length"] == 1

        net = cfg["net"]["critic"]
        self.obs_encoder = ObsEmbed((obs_cfg["self_obs"]["num_feature"] + obs_cfg["privileged_self_obs"]["num_feature"] + obs_cfg["task_obs"]["num_feature"]) * self.obsT_per_embedding, net["hidden_dim"] // self.obsEmbedding_per_token)

        self.obs_embedding_length = self.obsTP // self.obsT_per_embedding
        self.obs_time_embedding = nn.Parameter(torch.zeros(32, net["hidden_dim"] // self.obsEmbedding_per_token))

        self.privileged_info_encoder = ObsEmbed(obs_cfg["privileged_info"]["num_feature"], net["hidden_dim"])

        self.hidden_dim = net["hidden_dim"]
        self.transformer = Transformer(
            num_blocks=net["num_blocks"],
            hidden_dim=net["hidden_dim"],
            num_heads=net["num_heads"],
            ff_dim=net["hidden_dim"] * 2,
            # moe=True,
        )
        
        self.mlp_head = nn.Sequential(
            nn.Linear(net["hidden_dim"], net["hidden_dim"]),
            nn.SiLU(),
            nn.Linear(net["hidden_dim"], num_critic_heads),
        )

        self.self_obs_shape = [obs_cfg["self_obs"]["length"], obs_cfg["self_obs"]["num_feature"]]
        self.task_obs_shape = [obs_cfg["task_obs"]["length"], obs_cfg["task_obs"]["num_feature"]]
        self.privileged_self_obs_shape = [obs_cfg["privileged_self_obs"]["length"], obs_cfg["privileged_self_obs"]["num_feature"]]

    def forward(self, obs):
        # obs["task_obs"], obs["task_next_obs"] = apply_mask(obs["task_obs"], obs["task_next_obs"], obs.get("mask", None))

        B, D = obs["self_obs"].shape[0], self.hidden_dim

        obs_ = torch.cat([
            obs["self_obs"].reshape(B, *self.self_obs_shape)[:, -self.privileged_self_obs_shape[0]:, :],
            obs["privileged_self_obs"].reshape(B, *self.privileged_self_obs_shape),
            obs["task_obs"].reshape(B, 1, -1).repeat(1, self.privileged_self_obs_shape[0], 1),
        ], dim=-1)

        obs_embedding = self.obs_encoder(obs_.reshape(B, self.obs_embedding_length, -1))
        privileged_info_embedding = self.privileged_info_encoder(obs["privileged_info"])

        obs_embedding = obs_embedding + self.obs_time_embedding[-self.obs_embedding_length:, :].unsqueeze(0)
       
        obs_embedding = torch.cat([
            privileged_info_embedding.reshape(B, -1, D),
            obs_embedding.reshape(B, -1, D),
        ], dim=1)
        obs_embedding = self.transformer(obs_embedding)

        return self.mlp_head(obs_embedding[:, -1, :])

    @property
    def get_moe_balance_loss(self):
        return self.transformer.get_moe_balance_loss()


class ObsEmbed(nn.Module):
    def __init__(self, num_obs, hidden_dim):
        super(ObsEmbed, self).__init__()
        self.emb = nn.Sequential(
            nn.Linear(num_obs, 1024),
            nn.SiLU(),
            nn.Linear(1024, hidden_dim),
        )
    
    def forward(self, obs):
        return self.emb(obs)

class Attention(nn.Module):
    def __init__(self, depth, hidden_dim, num_heads):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        
    def forward(self, x):
        B, T, D = x.shape
        Tkv = T

        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = q.view(B, T, self.num_heads, self.head_dim)
        k = k.view(B, Tkv, self.num_heads, self.head_dim)
        v = v.view(B, Tkv, self.num_heads, self.head_dim)

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        
        attn_weights = (q @ k.transpose(-2, -1)) * self.scale
        # attn_weights = torch.nan_to_num(attn_weights)
        attn_weights = F.softmax(attn_weights, dim=-1)

        attn = attn_weights @ v
        attn = attn.transpose(1, 2).reshape(B, T, D)

        attn = self.out_proj(attn)
        return attn

class FeedForward(nn.Module):
    def __init__(self, hidden_dim, ff_dim):
        super(FeedForward, self).__init__()
        self.w1 = nn.Linear(hidden_dim, ff_dim, bias=False)
        self.w2 = nn.Linear(ff_dim, hidden_dim, bias=True)
        self.w3 = nn.Linear(hidden_dim, ff_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class MoE(nn.Module):
    def __init__(self, hidden_dim, ff_dim, num_experts=4, top_k=2, capacity_factor=1.25):
        super(MoE, self).__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.balance_loss = 0.0

        self.shared_expert = FeedForward(hidden_dim, ff_dim)
        self.experts = nn.ModuleList([FeedForward(hidden_dim, ff_dim) for _ in range(num_experts)])
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
    
    def _compute_balance_loss(self, probs):
        expert_usage = probs.mean(dim=0)
        expected_usage = 1.0 / self.num_experts
        balance_loss = torch.sum((expert_usage - expected_usage) ** 2)
        return balance_loss
    
    def _compute_routing(self, x):
        scores = self.gate(x)
        scores = scores.sigmoid()

        if self.training: 
            self.balance_loss = self._compute_balance_loss(scores)
            scores = scores + torch.rand_like(scores) * 0.1

        topk_scores, topk_indices = torch.topk(scores, self.top_k, dim=-1)
        topk_scores = topk_scores / (topk_scores.sum(dim=-1, keepdim=True) + 1e-6)
        return topk_scores, topk_indices
    
    def forward(self, x):
        B, T, D = x.shape
        z = self.shared_expert(x)

        x_flat = x.view(-1, D)
        topk_scores, topk_indices = self._compute_routing(x_flat)
        
        total_tokens = B * T
        capacity = int(total_tokens * self.top_k / self.num_experts * self.capacity_factor)
        capacity = max(capacity, 1)

        moe_output = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (topk_indices == i)
            if not mask.any(): continue

            token_indices, k_indices = torch.where(mask)
            if len(token_indices) == 0: continue

            if len(token_indices) > capacity:
                perm = torch.randperm(len(token_indices), device=x.device)[:capacity]
                token_indices, k_indices = token_indices[perm], k_indices[perm]
            expert_input = x_flat[token_indices]
            expert_output = expert(expert_input)
            expert_weights = topk_scores[token_indices, k_indices].unsqueeze(-1)
            moe_output.index_add_(0, token_indices, expert_output * expert_weights)
        
        # expert_outputs = []
        # for expert in self.experts:
        #     expert_outputs.append(expert(x_flat))
        # expert_outputs = torch.stack(expert_outputs, dim=1)  # [B*T, num_experts, D]
        
        # batch_size = x_flat.size(0)
        # topk_indices_expanded = topk_indices.unsqueeze(-1).expand(-1, -1, D)
        # selected_outputs = torch.gather(expert_outputs, 1, topk_indices_expanded)  # [B*T, top_k, D]
        
        # topk_scores_expanded = topk_scores.unsqueeze(-1)  # [B*T, top_k, 1]
        # moe_output = (selected_outputs * topk_scores_expanded).sum(dim=1)  # [B*T, D]

        return z + moe_output.view(B, T, D)


class TransformerBlock(nn.Module):
    def __init__(self, depth, hidden_dim, num_heads, ff_dim, moe):
        super(TransformerBlock, self).__init__()
        self.attn = Attention(depth, hidden_dim, num_heads)
        self.ffn = FeedForward(hidden_dim, ff_dim) if not moe else MoE(hidden_dim, ff_dim)
        self.attn_norm = RMSNorm(hidden_dim)
        self.ffn_norm = RMSNorm(hidden_dim)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x

class Transformer(nn.Module):
    def __init__(self, num_blocks, hidden_dim, num_heads, ff_dim, moe=False):
        super(Transformer, self).__init__()
        self.num_blocks = num_blocks
        self.blocks = nn.ModuleList([TransformerBlock(depth, hidden_dim, num_heads, ff_dim, moe) for depth in range(num_blocks)])

    def forward(self, x):
        for i, block in enumerate(self.blocks):
            x = block(x)
        return x
    
    def get_moe_balance_loss(self):
        loss = 0.0
        for block in self.blocks:
            if hasattr(block.ffn, "balance_loss"):
                loss += block.ffn.balance_loss
        return loss

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        
    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        # return F.rms_norm(x, (self.dim,), self.weight, self.eps)
        return self._norm(x) * self.weight