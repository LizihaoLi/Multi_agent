import copy, inspect, types
import os
import torch
from typing import Dict
import json
import numpy as np

from erl.modules._actor_critic_c1 import ActorCriticC1
from erl.utils import apply_mask, apply_g1_mask

def export_policy(policy: object, export_type: str, path: str, filename: str):
    
    if isinstance(policy, ActorCriticC1): 
        actor = ActorCriticC1Exporter(policy)
        actor.export(export_type, path, filename)
        return actor
    else:
        raise ValueError(f"Unsupported policy type: {type(policy)}")



class _ActorCriticC1_(torch.nn.Module):
    def __init__(self, policy: ActorCriticC1):
        super().__init__()
        if isinstance(policy, ActorCriticC1):
            actor = policy.actor
        else:
            raise ValueError("Unsupported policy type for export: {}".format(type(policy)))
        self.name = "actor_critic_c0"

        self.obs_cfg__self_obs__length = actor.obs_cfg["self_obs"]["length"]
        self.obs_cfg__task_obs__length = actor.obs_cfg["task_obs"]["length"]

        self.obs_cfg__self_obs__num_feature = actor.obs_cfg["self_obs"]["num_feature"]
        self.obs_cfg__task_obs__num_feature = actor.obs_cfg["task_obs"]["num_feature"]


        self.obsT = actor.obsT
        self.obsT_per_embedding = actor.obsT_per_embedding
        self.obsEmbedding_per_token = actor.obsEmbedding_per_token
        
        self.obs_encoder = copy.deepcopy(actor.obs_encoder)
        self.obs_embedding_length = actor.obs_embedding_length
        self.obs_time_embedding = copy.deepcopy(actor.obs_time_embedding)
        
        self.hidden_dim = copy.deepcopy(actor.hidden_dim)
        self.transformer = copy.deepcopy(actor.transformer)
        self.mlp_head = copy.deepcopy(actor.mlp_head)

        assert self.obsT == self.obs_cfg__self_obs__length
    
    def forward(self, self_obs, task_obs) -> torch.Tensor:
        return self._forward_core(self_obs, task_obs)
            
    def _forward_core(self, self_obs, task_obs) -> torch.Tensor:
        B, D = self_obs.shape[0], self.hidden_dim

        self_obs = self_obs.reshape(-1, self.obs_cfg__self_obs__length, self.obs_cfg__self_obs__num_feature)
        task_obs = task_obs.reshape(-1, self.obs_cfg__task_obs__length, self.obs_cfg__task_obs__num_feature).repeat(1, self.obs_embedding_length, 1)
        
        obs_embedding = self.obs_encoder(torch.cat([self_obs, task_obs], dim=-1))
        obs_embedding = obs_embedding + self.obs_time_embedding[-self.obs_embedding_length:, :].unsqueeze(0)
        obs_embedding = self.transformer(obs_embedding.reshape(B, -1, D))
        
        return self.mlp_head(obs_embedding[:, -1, :])

    def export(self, export_type, path, filename):
        if export_type == "jit": self._export_jit(path, filename)
        if export_type == "onnx": self._export_onnx(path, filename)
        self._export_cfg(os.path.join(path, "actor.json"))
    
    def _export_jit(self, path, filename):
        raise NotImplementedError
    
    def _export_onnx(self, path, filename):
        raise NotImplementedError
    
    def _export_cfg(self, filepath):
        obs_cfg = {
            "self_obs": {
                "shape": [self.obs_cfg__self_obs__length, self.obs_cfg__self_obs__num_feature], 
                "is_buf": True}, 
            "task_obs": {
                "shape": [self.obs_cfg__task_obs__length, self.obs_cfg__task_obs__num_feature], 
                "is_buf": True},
        }
        with open(filepath, "w") as json_file:
            json.dump(obs_cfg, json_file)

class ActorCriticC1Exporter(_ActorCriticC1_):
    def __init__(self, policy: ActorCriticC1):
        super().__init__(policy)
        self._selfobs = self.obs_cfg__self_obs__num_feature
        self._taskobs = self._selfobs + 3
        self._hselfobs = self._taskobs + (self.obs_cfg__self_obs__length - 1) * self.obs_cfg__self_obs__num_feature

        self._allinputdim = self._hselfobs

    def forward(self, obs) -> torch.Tensor:
        # self_obs, task_obs, hidden [history_self_obs]
        self_obs = obs[:, :self._selfobs]
        task_obs = obs[:, self._selfobs: self._taskobs]
        history_self_obs = obs[:, self._taskobs: self._hselfobs].reshape(-1, self.obs_cfg__self_obs__length - 1, self.obs_cfg__self_obs__num_feature)

        self_obs = torch.cat([history_self_obs, self_obs.unsqueeze(1)], dim=1)

        action = self._forward_core(self_obs, task_obs)
        history_self_obs = self_obs[:, 1:, :].reshape(-1, (self.obs_cfg__self_obs__length - 1) * self.obs_cfg__self_obs__num_feature)
        return torch.cat([
            action, 
            history_self_obs, 
        ], dim=-1)

    def _export_jit(self, path, filename):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, filename)
        self.to("cpu")
        traced_script_module = torch.jit.script(self)
        traced_script_module.save(path)
    
    def _export_onnx(self, path, filename):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, filename)
        self.to("cpu")
        obs = torch.zeros(1, self._allinputdim)
        torch.onnx.export(
            self,
            (obs),
            path,
            export_params=True,
            opset_version=13,
            verbose=False,
            input_names=["obs"],
            output_names=["output"],
            # dynamic_axes={"obs": {0: "batch_size"}, "output": {0: "batch_size"}},
        )




def process_obs_if_use_jit_or_onnx(obs, jit_or_onnx):

    if jit_or_onnx.name == "actor_critic_c0":
        # self_obs_hist = obs[:, :(hist_length-1) * num_self_obs]
        # cur_obs = obs[:, (hist_length-1) * num_self_obs:]
        # return torch.cat([cur_obs, self_obs_hist], dim=-1)
        return
