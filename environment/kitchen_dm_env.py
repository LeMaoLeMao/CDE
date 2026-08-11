# This code is adapted from plan-seq-learn (https://github.com/mihdalal/planseqlearn)

from environment.wrappers import *
import kitchen_env
gym.register_envs(kitchen_env)


SEGMENTATION_ID = {'slide cabinet': [167., 168., 169.],
                   'hinge cabinet': [202., 203., 204.],
                   'microwave': [220., 221., 222.],
                   'light switch': [145., 146.],
                   'top burner': [137., 138., 139.],}

class TaskWrapper(SubTaskDecomposition):
    def __init__(self, env, sub_tasks):
        super().__init__(env, None, sub_tasks)

    def reset(self, **kwargs):
        observation = self._env.reset(**kwargs)
        self.current_task = self._env.tasks_to_complete[0]
        return observation

    def step(self, action: int, **kwargs):
        observation, reward, terminated, truncated, info = self._env.step(action)
        if len(self._env.tasks_to_complete) > 0:
            self.current_task = self._env.tasks_to_complete[0]

        done = terminated or truncated
        return observation, reward, done, info


    def check_success(self):
        num_tasks = len(self.sub_tasks)
        success = len(self._env.episode_task_completions) == num_tasks
        return success

    def __getattr__(self, name):
        return getattr(self._env, name)

class Kitchen_Wrapper(dm_env.Environment):
    def __init__(
        self,
        env: str,
        discount=1.0,
        reward_scaling=1.,
    ):
        self.discount = discount
        self._env = env

        self._reset_next_step = True
        self.current_step = 0
        self.episode_total_score = 0
        self._observation_spec = None
        self._action_spec = None
        self.reward_scaling = reward_scaling

    def reset(self, **kwargs) -> dm_env.TimeStep:
        self._reset_next_step = False
        self.current_step = 0
        self.episode_total_score = 0
        observation, info = self._env.reset(**kwargs)
        observation = observation['observation'].astype(self._env.observation_space.dtype)
        self.current_step += 1
        return dm_env.restart(observation)

    def check_success(self):
        success = len(self._env.episode_task_completions) == 1
        return success

    def step(self, action: int, **kwargs) -> dm_env.TimeStep:
        if self._reset_next_step:
            return self.reset()

        observation, reward, done, info = self._env.step(action)
        self.current_step += 1

        observation = observation['observation'].astype(self._env.observation_space.dtype)

        success = self.check_success()

        reward_dict = {"reward": self.reward_scaling * reward, "success": success, **info}
        if done or success:
            self._reset_next_step = True
            return dm_env.truncation(reward_dict, observation, self.discount)

        return dm_env.transition(reward_dict, observation, self.discount)

    def observation_spec(self) -> specs.BoundedArray:
        if self._observation_spec is not None:
            return self._observation_spec

        spec = get_env_observation_spec(self._env)

        self._observation_spec = spec
        return self._observation_spec

    def action_spec(self) -> specs.BoundedArray:
        if self._action_spec is not None:
            return self._action_spec

        spec = get_env_action_spec(self._env)

        self._action_spec = spec
        return self._action_spec

    def __getattr__(self, name):
        return getattr(self._env, name)

    def render(self, render_mode='rgb_array', camera_name=None, segmentation=False, width=None, height=None):
        return self._env.unwrapped.robot_env.render(render_mode=render_mode,
                                          camera_name=camera_name,
                                          segmentation=segmentation,
                                          width=width,
                                          height=height)

def make_kitchen(frame_stack,
                 action_repeat,
                 seed=0,
                 sub_tasks=['microwave'],
                 camera_name='eye_in_hand',
                 pixel_thresh=100,
                 height=84,
                 width=84,
                 noisy_mask_drop=0.,
                 has_success_metric=False,
                use_recons_reward=False,
                 reward_scaling=1.):

    env = gym.make('FrankaKitchen-v2',
                   tasks_to_complete=sub_tasks,
                   render_mode='rgb_array',
                   camera_name=camera_name,
                   height=height,
                   width=width,)


    _ = env.reset(seed=seed)
    env = TaskWrapper(env, sub_tasks)
    env = Kitchen_Wrapper(env,
                          reward_scaling=reward_scaling)
    env = ActionDTypeWrapper(env, np.float32)
    env = ActionRepeatWrapper(env,
                              action_repeat,
                              has_success_metric=has_success_metric)
    env = ActionScaleWrapper(env, minimum=-1.0, maximum=+1.0)

    rgb_key = "pixels"
    segmentation_key = "segmentation"
    presence_key = 'presence'
    activation_key = 'activation'

    env = PixelsWrapper(env,
                        pixels_only=False,
                        render_kwargs=dict(height=84,
                                           width=84),
                        observation_key=rgb_key)

    env = SegmentationWrapper(env,
                              render_kwargs=dict(segmentation=True,
                                                 height=84,
                                                 width=84),
                              segmentation_id=SEGMENTATION_ID,
                              observation_key=segmentation_key,
                              presence_key=presence_key,
                              pixel_thresh=pixel_thresh,
                              prob_drop=noisy_mask_drop)

    env = ActivationWrapper(env,
                            activation_key=activation_key)

    env = RewardShapingWrapper(env,
                                has_success_metric=has_success_metric,
                                use_recons_reward=use_recons_reward,
                                segmentation_key=segmentation_key,
                               pixel_thresh=pixel_thresh)

    env = FrameStackWrapper(env,
                            frame_stack,
                            rgb_key)
    env = MaskStackWrapper(env,
                           frame_stack,
                           segmentation_key)
    env = ExtendedTimeStepWrapper(env,
                                  has_success_metric=has_success_metric)
    return env



