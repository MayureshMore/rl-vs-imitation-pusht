import torch
from stable_baselines3 import SAC

from pushtbench.envs import make_rl_env
from pushtbench.rl import FreezeActor, actor_params


def test_freeze_actor_also_pins_the_entropy_coefficient():
    model = SAC("MlpPolicy", make_rl_env(), seed=0, learning_starts=0, buffer_size=1_000, device="cpu")
    cb = FreezeActor(actor_params(model), steps=100)
    cb.init_callback(model)
    cb.on_training_start({}, {})
    start = model.log_ent_coef.detach().clone()
    weight = next(model.actor.parameters())
    assert not weight.requires_grad and cb.frozen

    # While frozen, any update to the coefficient is undone at the next step.
    with torch.no_grad():
        model.log_ent_coef += 3.0
    model.num_timesteps = 50
    cb.on_step()
    assert torch.equal(model.log_ent_coef.detach(), start)

    # From `steps` on, the actor trains again and the coefficient is free to move.
    model.num_timesteps = 100
    cb.on_step()
    assert weight.requires_grad and not cb.frozen
    with torch.no_grad():
        model.log_ent_coef += 3.0
    model.num_timesteps = 150
    cb.on_step()
    assert torch.allclose(model.log_ent_coef.detach(), start + 3.0)
