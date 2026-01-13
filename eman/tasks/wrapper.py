import json
import os
import torch

class Buffer:
    def __init__(self, length, *shape, device):
        self.length = length
        self.shape = shape
        self.device = device
        self._data = torch.zeros((length, *shape), dtype=torch.float32, device=device)
        self.counter = 0

    def append(self, value):
        if self.counter == 0:
            self._data[:] = value
        else:
            self._data[:-1] = self._data[1:].clone()
            self._data[-1] = value
        self.counter += 1

    @property
    def data(self):
        return self._data.clone()

    def reset(self):
        self.counter = 0
        self._data[:] = 0.0


class ActorWrapper:
    def __init__(self, actor_path: str, device: str):
        self.device = device
        self._load(actor_path)
        self._register_buffer()
        self.warm_up()

    def _load(self, actor_path):
        if os.path.basename(actor_path).endswith(".pt"):
            model = torch.jit.load(actor_path).to(self.device)
            self.actor = model
        elif os.path.basename(actor_path).endswith(".onnx"):
            raise NotImplementedError
        else:
            raise ValueError(f"Unsupported actor file format: {actor_path}")

        cfg_path = ".".join(actor_path.split('.')[:-1]) + ".json"
        if os.path.exists(cfg_path):
            # cfg: {"self_obs": {"shape":[32, 93], "is_buf": true}, "task_obs": {"shape":[32, 3], "is_buf": true}}
            with open(cfg_path, 'r', encoding='utf-8') as f:
                self.cfg = json.load(f)
        else:
            raise ValueError(f"Configuration file not found: {cfg_path}")

    def _register_buffer(self):
        for k, v in self.cfg.items():
            if v["is_buf"]:
                buffer = Buffer(*v["shape"], device=self.device)
                setattr(self, f"{k}_buf", buffer)

    def __call__(self, **kwargs):
        actor_inputs = {}

        for k, v in kwargs.items():
            if self.cfg.get(k, {}).get("is_buf", False):
                buffer_attr = f"{k}_buf"
                if hasattr(self, buffer_attr):
                    buffer = getattr(self, buffer_attr)
                    buffer.append(v)
                    input = buffer.data
                else:
                    raise ValueError(f"Buffer for {k} not found in actor wrapper.")
            else:
                input = v
            actor_inputs[k] = input.unsqueeze(0)
        
        # return self.actor(**actor_inputs).squeeze(0)
        output = self.actor(
            torch.cat([
                actor_inputs["self_obs"][:, -1, :], 
                actor_inputs["task_obs"][:, -1, :], 
                actor_inputs["task_next_obs"].reshape(-1, self.cfg["task_next_obs"]["shape"][0] * self.cfg["task_next_obs"]["shape"][1]),
                actor_inputs["mask"],
                actor_inputs["self_obs"][:, :-1, :].reshape(-1, (self.cfg["self_obs"]["shape"][0]-1) * self.cfg["self_obs"]["shape"][1]),
                actor_inputs["task_obs"][:, :-1, :].reshape(-1, (self.cfg["task_obs"]["shape"][0]-1) * self.cfg["task_obs"]["shape"][1]),
            ], dim=-1)
        )
        assert (output[:, 29:] == torch.cat([
            actor_inputs["self_obs"][:, 1:, :].reshape(-1, (self.cfg["self_obs"]["shape"][0]-1) * self.cfg["self_obs"]["shape"][1]),
            actor_inputs["task_obs"][:, 1:, :].reshape(-1, (self.cfg["task_obs"]["shape"][0]-1) * self.cfg["task_obs"]["shape"][1]),
        ], dim=-1)).all()
        return output[0, :29]


    def warm_up(self):
        actor_inputs = {}
        for k, v in self.cfg.items():
            input = torch.zeros(v["shape"][1:] if v["is_buf"] else v["shape"], dtype=torch.float32, device=self.device) #.unsqueeze(0)
            actor_inputs[k] = input
        for _ in range(5):
            self(**actor_inputs)
        self.reset()  # Reset buffers after warm-up

    def reset(self):
        for k, v in self.cfg.items():
            if v.get("is_buf", False):
                buffer_attr = f"{k}_buf"
                getattr(self, buffer_attr).reset()

class ActorWrapper2:
    def __init__(self, actor_path: str, device: str):
        self.device = device
        self._load(actor_path)
        self._register_hidden_states()

    def _load(self, actor_path):
        if os.path.basename(actor_path).endswith(".pt"):
            model = torch.jit.load(actor_path).to(self.device)
            self.actor = model
        elif os.path.basename(actor_path).endswith(".onnx"):
            raise NotImplementedError
        else:
            raise ValueError(f"Unsupported actor file format: {actor_path}")

        cfg_path = ".".join(actor_path.split('.')[:-1]) + ".json"
        if os.path.exists(cfg_path):
            # cfg: {"self_obs": {"shape":[32, 93], "is_buf": true}, "task_obs": {"shape":[32, 3], "is_buf": true}}
            with open(cfg_path, 'r', encoding='utf-8') as f:
                self.cfg = json.load(f)
        else:
            raise ValueError(f"Configuration file not found: {cfg_path}")

    def _register_hidden_states(self):
        self.hidden_states = torch.zeros(
            21 + 25 * 90 + 25 * 12 + \
            (self.cfg["self_obs"]["shape"][0] - 1) * self.cfg["self_obs"]["shape"][1] + \
            (self.cfg["task_obs"]["shape"][0] - 1) * self.cfg["task_obs"]["shape"][1]
            , dtype=torch.float32, device=self.device)

    # flag, current_self_obs, root_rot, keypoints, rootwrist, mask
    # [last_root, start_root, start_offset, history_self_obs, history_task_obs, history_keypoints]
    def __call__(self, **kwargs):
        actor_input = torch.cat([
            kwargs["flag"],
            kwargs["self_obs"],
            kwargs["root_rot"],
            kwargs["keypoints"],
            kwargs["rootwrist"],
            kwargs["mask"],
            self.hidden_states,
        ]).to(dtype=torch.float32, device=self.device).unsqueeze(0)
        actor_output = self.actor(actor_input)
        actor_output = actor_output.squeeze().cpu().detach().numpy()

        self.hidden_states[:] = torch.tensor(actor_output[29 + 90:], dtype=torch.float32, device=self.device)
        return actor_output[:29], actor_output[29:29 + 90] # action, visualization

class ActorWrapperCmd:
    def __init__(self, actor_path: str, device: str):
        self.device = device
        self._load(actor_path)
        self._register_hidden_states()

        self.warm = False

    def _load(self, actor_path):
        if os.path.basename(actor_path).endswith(".pt"):
            model = torch.jit.load(actor_path).to(self.device)
            self.actor = model
        elif os.path.basename(actor_path).endswith(".onnx"):
            raise NotImplementedError
        else:
            raise ValueError(f"Unsupported actor file format: {actor_path}")

        cfg_path = ".".join(actor_path.split('.')[:-1]) + ".json"
        if os.path.exists(cfg_path):
            # cfg: {"self_obs": {"shape":[32, 93], "is_buf": true}, "task_obs": {"shape":[1, 3], "is_buf": true}}
            with open(cfg_path, 'r', encoding='utf-8') as f:
                self.cfg = json.load(f)
        else:
            raise ValueError(f"Configuration file not found: {cfg_path}")

    def _register_hidden_states(self):
        self.hidden_states = torch.zeros(
            (self.cfg["self_obs"]["shape"][0] - 1) * self.cfg["self_obs"]["shape"][1], dtype=torch.float32, device=self.device)
    
    def _init_hidden_states(self,self_obs):
        self.hidden_states[:] = self_obs.repeat((self.cfg["self_obs"]["shape"][0] - 1))
        self.warm = True

    # current_self_obs, task_obs, hidden_states [history_self_obs]
    def __call__(self, **kwargs):
        actor_input = torch.cat([
            kwargs["self_obs"],
            kwargs["task_obs"],
            self.hidden_states,
        ]).to(dtype=torch.float32, device=self.device).unsqueeze(0)

        actor_output = self.actor(actor_input)
        actor_output = actor_output.squeeze().cpu().detach().numpy()

        self.hidden_states[:] = torch.tensor(actor_output[29:], dtype=torch.float32, device=self.device)

        return actor_output[:29], None # action
