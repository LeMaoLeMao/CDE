# noqa: D104
from gymnasium.envs.registration import register

from kitchen_env.core import GoalEnv
# from kitchen_env.envs.maze import maps
# from kitchen_env.envs.multiagent_mujoco import mamujoco_v1

__version__ = "1.3.1"


def register_robotics_envs():
    register(
        id="FrankaKitchen-v2",
        entry_point="kitchen_env.envs.franka_kitchen:KitchenEnv",
        max_episode_steps=280,
    )


register_robotics_envs()


try:
    import sys

    from farama_notifications import notifications

    if (
        "kitchen_env" in notifications
        and __version__ in notifications["kitchen_env"]
    ):
        print(notifications["kitchen_env"][__version__], file=sys.stderr)
except Exception:  # nosec
    pass
