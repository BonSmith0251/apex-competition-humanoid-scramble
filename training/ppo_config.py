"""Initial recurrent PPO settings, adapted from the user's local sprint trainer."""


def train_cfg():
    return {
        "num_steps_per_env": 32, "save_interval": 100, "logger": "tensorboard",
        "obs_groups": {"policy": ["policy"], "critic": ["policy", "privileged"]},
        "policy": {
            "class_name": "ActorCriticRecurrent", "actor_obs_normalization": True,
            "critic_obs_normalization": True, "actor_hidden_dims": [256, 128],
            "critic_hidden_dims": [256, 128], "activation": "elu", "init_noise_std": 0.35,
            "noise_std_type": "log", "rnn_type": "gru", "rnn_hidden_dim": 256,
            "rnn_num_layers": 1,
        },
        "algorithm": {
            "class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 8,
            "clip_param": 0.2, "gamma": 0.99, "lam": 0.95, "value_loss_coef": 1.0,
            "entropy_coef": 0.002, "learning_rate": 3e-4, "max_grad_norm": 1.0,
            "schedule": "adaptive", "desired_kl": 0.01,
        },
    }
