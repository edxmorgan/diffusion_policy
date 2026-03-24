from dataclasses import dataclass
import torch
from torch.utils.data import Dataset
import math
import torch.nn as nn


@dataclass
class ActionChunkConfig:
    obs_dim: int      # dimension of observation vector o_t
    act_dim: int      # dimension of action a_t
    horizon: int      # number of future steps H in each chunk


class ActionChunkDataset(Dataset):
    """
    Offline dataset for diffusion policy.

    Each item is:
        obs_t:  (obs_dim,)
        act_seq: (H, act_dim)
    """

    def __init__(
        self,
        obs_episodes: list[torch.Tensor],
        act_episodes: list[torch.Tensor],
        cfg: ActionChunkConfig,
    ):
        super().__init__()
        assert len(obs_episodes) == len(act_episodes), "obs and act episode counts differ"

        self.obs_eps = obs_episodes
        self.act_eps = act_episodes
        self.cfg = cfg

        self._indices: list[tuple[int, int]] = []  # (episode_id, t)

        H = cfg.horizon
        for ep_id, (O, A) in enumerate(zip(self.obs_eps, self.act_eps)):
            assert O.shape[0] == A.shape[0], f"length mismatch in episode {ep_id}"
            assert O.shape[1] == cfg.obs_dim, f"obs_dim mismatch in episode {ep_id}"
            assert A.shape[1] == cfg.act_dim, f"act_dim mismatch in episode {ep_id}"

            T = O.shape[0]
            # last index where we can take a full horizon
            max_start = T - H
            if max_start <= 0:
                continue  # episode too short, skip

            for t in range(max_start):
                self._indices.append((ep_id, t))

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_id, t = self._indices[idx]
        O = self.obs_eps[ep_id]
        A = self.act_eps[ep_id]

        H = self.cfg.horizon

        obs_t = O[t]                  # (obs_dim,)
        act_chunk = A[t : t + H]      # (H, act_dim)

        return {
            "obs": obs_t,
            "actions": act_chunk,
            "episode": torch.tensor(ep_id, dtype=torch.long),
            "t": torch.tensor(t, dtype=torch.long),
        }

@dataclass
class DiffusionConfig:
    num_steps: int = 100          # total diffusion steps K
    schedule: str = "cosine"      # beta schedule type

def cosine_beta_schedule(num_steps: int, s: float = 0.008) -> torch.Tensor:
    """
    Cosine noise schedule from Nichol & Dhariwal.
    Produces betas of shape (num_steps,).
    """
    steps = num_steps + 1
    x = torch.linspace(0, num_steps, steps, dtype=torch.float64)

    # cumulative product of alphas follows a cosine curve
    alphas_cumprod = torch.cos(((x / num_steps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

    # betas = 1 - (ᾱ_t / ᾱ_{t-1})
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = torch.clamp(betas, 1e-5, 0.999)

    return betas.float()   # shape (num_steps,)

class ActionDiffusionForward(nn.Module):
    """
    Implements the forward noising process q(x_t | x_0)
    for action sequences.

    x_0: (B, H, A) clean action chunk
    t:   (B,) diffusion step index
    """
    def __init__(self, cfg: DiffusionConfig):
        super().__init__()

        K = cfg.num_steps
        betas = cosine_beta_schedule(K)     # (K,)
        alphas = 1.0 - betas                # (K,)
        alphas_cumprod = torch.cumprod(alphas, dim=0)  # (K,)

        # register buffers (moved with .to(device), but not trainable)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)

        self.register_buffer("sqrt_alphas_cumprod",
                             torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod",
                             torch.sqrt(1.0 - alphas_cumprod))

        self.num_steps = K

    def q_sample(
        self,
        x0: torch.Tensor,        # (B, H, A)
        t: torch.Tensor,         # (B,) long
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Produce x_t using the closed form:

            x_t = sqrt(a_bar_t) * x0 + sqrt(1 - a_bar_t) * noise

        Returns x_t with the same shape as x0.
        """
        if noise is None:
            noise = torch.randn_like(x0)

        # gather per batch element
        sqrt_a_bar = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)

        return sqrt_a_bar * x0 + sqrt_one_minus * noise
