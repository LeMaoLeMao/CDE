import random
from collections import deque
from typing import Any, NamedTuple
import dm_env
import numpy as np
from dm_env import StepType, specs
import gymnasium as gym
import collections

STATE_KEY = 'state'

class ExtendedTimeStep(NamedTuple):
    step_type: Any
    reward: Any
    discount: Any
    observation: Any
    action: Any

    def first(self):
        return self.step_type == StepType.FIRST

    def mid(self):
        return self.step_type == StepType.MID

    def last(self):
        return self.step_type == StepType.LAST

    def __getitem__(self, attr):
        if isinstance(attr, str):
            return getattr(self, attr)
        else:
            return tuple.__getitem__(self, attr)


class ActionRepeatWrapper(dm_env.Environment):

    def __init__(self, env, num_repeats, has_success_metric=False):
        self._env = env
        self._num_repeats = num_repeats
        self.has_success_metric = has_success_metric

    def step(self, action):
        if self.has_success_metric:
            reward = 0.0
            success = False
            discount = 1.0
            for _ in range(self._num_repeats):
                time_step = self._env.step(action)
                reward += (time_step.reward["reward"] or 0.0) * discount
                success = success or time_step.reward["success"]
                discount *= time_step.discount
                if time_step.last():
                    break
            reward_dict = {"reward": reward, "success": success}
            return time_step._replace(reward=reward_dict, discount=discount)
        else:
            reward = 0.0
            discount = 1.0
            for _ in range(self._num_repeats):
                time_step = self._env.step(action)
                reward += (time_step.reward or 0.0) * discount
                discount *= time_step.discount
                if time_step.last():
                    break
            return time_step._replace(reward=reward, discount=discount)

    def observation_spec(self):
        return self._env.observation_spec()

    def action_spec(self):
        return self._env.action_spec()

    def reset(self):
        return self._env.reset()

    def __getattr__(self, name):
        return getattr(self._env, name)


class FrameStackWrapper(dm_env.Environment):
    def __init__(self, env, num_frames, frame_keys=None):
        self._env = env
        self._num_frames = num_frames

        if frame_keys is None:
            frame_keys = ["pixels"]
        if not isinstance(frame_keys, list):
            frame_keys = [frame_keys]
        self._frame_keys = frame_keys

        self._frames = [
            deque([], maxlen=num_frames) for _ in range(len(frame_keys))
        ]

        wrapped_obs_spec = env.observation_spec()
        for key in frame_keys:
            assert key in wrapped_obs_spec

            frame_shape = wrapped_obs_spec[key].shape
            frame_dtype = wrapped_obs_spec[key].dtype
            # remove batch dim
            if len(frame_shape) == 4:
                frame_shape = frame_shape[1:]
            wrapped_obs_spec[key] = specs.BoundedArray(shape=np.concatenate(
                [[frame_shape[2] * num_frames], frame_shape[:2]], axis=0),
                                                       dtype=frame_dtype,
                                                       minimum=0,
                                                       maximum=255,
                                                       name="observation")
        self._obs_spec = wrapped_obs_spec

    def _transform_observation(self, time_step):
        obs = time_step.observation
        for i, key in enumerate(self._frame_keys):
            assert len(self._frames[i]) == self._num_frames
            stacked_frames = np.concatenate(list(self._frames[i]), axis=0)
            obs[key] = stacked_frames
        return time_step._replace(observation=obs)

    def _extract_pixels(self, time_step, key):
        pixels = time_step.observation[key]
        # remove batch dim
        if len(pixels.shape) == 4:
            pixels = pixels[0]
        return pixels.transpose(2, 0, 1).copy()

    def reset(self):
        time_step = self._env.reset()
        for i, key in enumerate(self._frame_keys):
            pixels = self._extract_pixels(time_step, key)
            for _ in range(self._num_frames):
                self._frames[i].append(pixels)
        return self._transform_observation(time_step)

    def step(self, action):
        time_step = self._env.step(action)
        for i, key in enumerate(self._frame_keys):
            pixels = self._extract_pixels(time_step, key)
            self._frames[i].append(pixels)
        return self._transform_observation(time_step)

    def observation_spec(self):
        return self._obs_spec

    def action_spec(self):
        return self._env.action_spec()

    def __getattr__(self, name):
        return getattr(self._env, name)


class MaskStackWrapper(dm_env.Environment):
    def __init__(self,
                 env,
                 num_frames,
                 segmentation_key='segmentation'):
        self.sub_tasks = env.sub_tasks
        self._env = env
        self._num_frames = num_frames

        self._segmentation_keys = segmentation_key
        self._segs = deque([], maxlen=num_frames)

        wrapped_obs_spec = env.observation_spec()

        seg_shape = wrapped_obs_spec[segmentation_key].shape
        seg_dtype = wrapped_obs_spec[segmentation_key].dtype
        wrapped_obs_spec[segmentation_key] = specs.BoundedArray(shape=(seg_shape[0], num_frames, *seg_shape[1:]),
                                                   dtype=seg_dtype,
                                                   minimum=0,
                                                   maximum=1)
        self._obs_spec = wrapped_obs_spec

    def _transform_observation(self, time_step):
        obs = time_step.observation
        assert len(self._segs) == self._num_frames
        stacked_frames = np.stack(list(self._segs), axis=1) # [object_num, t, h, w]
        obs[self._segmentation_keys] = stacked_frames
        return time_step._replace(observation=obs)

    def _extract_segs(self, time_step, key):
        segs = time_step.observation[key]
        return segs.copy()

    def reset(self):
        time_step = self._env.reset()
        segs = self._extract_segs(time_step, self._segmentation_keys)
        for _ in range(self._num_frames):
            self._segs.append(segs)
        return self._transform_observation(time_step)

    def step(self, action):
        time_step = self._env.step(action)
        segs = self._extract_segs(time_step, self._segmentation_keys)
        self._segs.append(segs)
        return self._transform_observation(time_step)

    def observation_spec(self):
        return self._obs_spec

    def action_spec(self):
        return self._env.action_spec()

    def __getattr__(self, name):
        return getattr(self._env, name)


class ActionDTypeWrapper(dm_env.Environment):
    def __init__(self, env, dtype):
        self._env = env
        wrapped_action_spec = env.action_spec()
        self._action_spec = specs.BoundedArray(wrapped_action_spec.shape, dtype,
                                               wrapped_action_spec.minimum,
                                               wrapped_action_spec.maximum,
                                               "action")

    def step(self, action):
        action = action.astype(self._env.action_spec().dtype)
        return self._env.step(action)

    def observation_spec(self):
        return self._env.observation_spec()

    def action_spec(self):
        return self._action_spec

    def reset(self):
        return self._env.reset()

    def __getattr__(self, name):
        return getattr(self._env, name)


class ExtendedTimeStepWrapper(dm_env.Environment):

    def __init__(self, env, has_success_metric=False):
        self._env = env
        self.has_success_metric = has_success_metric

    def reset(self):
        time_step = self._env.reset()
        return self._augment_time_step(time_step)

    def step(self, action):
        time_step = self._env.step(action)
        return self._augment_time_step(time_step, action)

    def _augment_time_step(self, time_step, action=None):
        if action is None:
            action_spec = self.action_spec()
            action = np.zeros(action_spec.shape, dtype=action_spec.dtype)
        if time_step.reward is None and self.has_success_metric:
            reward = {"reward": 0.0, "success": 0}
        elif time_step.reward is None:
            reward = 0.0
        else:
            reward = time_step.reward
        return ExtendedTimeStep(observation=time_step.observation,
                                step_type=time_step.step_type,
                                action=action,
                                reward=reward,
                                discount=time_step.discount or 1.0)

    def observation_spec(self):
        return self._env.observation_spec()

    def action_spec(self):
        return self._env.action_spec()

    def __getattr__(self, name):
        return getattr(self._env, name)

class PixelsWrapper(dm_env.Environment):
    def __init__(self, env, pixels_only=True, render_kwargs=None,
                 observation_key='pixels'):
      if render_kwargs is None:
        render_kwargs = {}

      wrapped_observation_spec = env.observation_spec()

      if isinstance(wrapped_observation_spec, specs.Array):
        self._observation_is_dict = False
        invalid_keys = set([STATE_KEY])
      elif isinstance(wrapped_observation_spec, collections.abc.MutableMapping):
        self._observation_is_dict = True
        invalid_keys = set(wrapped_observation_spec.keys())
      else:
        raise ValueError('Unsupported observation spec structure.')

      if not pixels_only and observation_key in invalid_keys:
        raise ValueError('Duplicate or reserved observation key {!r}.'
                         .format(observation_key))

      if pixels_only:
        self._observation_spec = collections.OrderedDict()
      elif self._observation_is_dict:
        self._observation_spec = wrapped_observation_spec.copy()
      else:
        self._observation_spec = collections.OrderedDict()
        self._observation_spec[STATE_KEY] = wrapped_observation_spec

      pixels = env.render(**render_kwargs)
      pixels_spec = specs.Array(
          shape=pixels.shape, dtype=pixels.dtype, name=observation_key)
      self._observation_spec[observation_key] = pixels_spec

      self._env = env
      self._pixels_only = pixels_only
      self._render_kwargs = render_kwargs
      self._observation_key = observation_key

    def reset(self):
      time_step = self._env.reset()
      return self._add_pixel_observation(time_step)

    def step(self, action):
      time_step = self._env.step(action)
      return self._add_pixel_observation(time_step)

    def observation_spec(self):
      return self._observation_spec

    def action_spec(self):
      return self._env.action_spec()

    def _add_pixel_observation(self, time_step):
      if self._pixels_only:
        observation = collections.OrderedDict()
      elif self._observation_is_dict:
        observation = type(time_step.observation)(time_step.observation)
      else:
        observation = collections.OrderedDict()
        observation[STATE_KEY] = time_step.observation

      pixels = self._env.render(**self._render_kwargs)
      observation[self._observation_key] = pixels
      return time_step._replace(observation=observation)

    def __getattr__(self, name):
      return getattr(self._env, name)


class ActionScaleWrapper(dm_env.Environment):
    __slots__ = ("_action_spec", "_env", "_transform")

    def __init__(self, env, minimum, maximum):
      _ACTION_SPEC_MUST_BE_BOUNDED_ARRAY = (
        "`env.action_spec()` must return a single `BoundedArray`, got: {}.")
      _MUST_BE_FINITE = "All values in `{name}` must be finite, got: {bounds}."
      _MUST_BROADCAST = (
        "`{name}` must be broadcastable to shape {shape}, got: {bounds}.")
      action_spec = env.action_spec()
      if not isinstance(action_spec, specs.BoundedArray):
        raise ValueError(_ACTION_SPEC_MUST_BE_BOUNDED_ARRAY.format(action_spec))

      minimum = np.array(minimum)
      maximum = np.array(maximum)
      shape = action_spec.shape
      orig_minimum = action_spec.minimum
      orig_maximum = action_spec.maximum
      orig_dtype = action_spec.dtype

      def validate(bounds, name):
        if not np.all(np.isfinite(bounds)):
          raise ValueError(_MUST_BE_FINITE.format(name=name, bounds=bounds))
        try:
          np.broadcast_to(bounds, shape)
        except ValueError:
          raise ValueError(_MUST_BROADCAST.format(
              name=name, bounds=bounds, shape=shape))

      validate(minimum, "minimum")
      validate(maximum, "maximum")
      validate(orig_minimum, "env.action_spec().minimum")
      validate(orig_maximum, "env.action_spec().maximum")

      scale = (orig_maximum - orig_minimum) / (maximum - minimum)

      def transform(action):
        new_action = orig_minimum + scale * (action - minimum)
        return new_action.astype(orig_dtype, copy=False)

      dtype = np.result_type(minimum, maximum, orig_dtype)
      self._action_spec = action_spec.replace(
          minimum=minimum, maximum=maximum, dtype=dtype)
      self._env = env
      self._transform = transform

    def step(self, action):
      return self._env.step(self._transform(action))

    def reset(self):
      return self._env.reset()

    def observation_spec(self):
      return self._env.observation_spec()

    def action_spec(self):
      return self._action_spec

    def __getattr__(self, name):
      return getattr(self._env, name)


class ActivationWrapper(dm_env.Environment):
    def __init__(self, env, activation_key='activation'):
        self.sub_tasks = env.sub_tasks
        wrapped_observation_spec = env.observation_spec()
        self._observation_spec = wrapped_observation_spec.copy()
        activation_spec = specs.Array(
            shape=(len(self.sub_tasks), ), dtype=np.bool_, name=activation_key)
        self._observation_spec[activation_key] = activation_spec
        self._env = env
        self._activation_key = activation_key

    def observation_spec(self):
        return self._observation_spec

    def action_spec(self):
        return self._env.action_spec()

    def reset(self):
        time_step = self._env.reset()
        return self.add_activation_to_observation(time_step)

    def step(self, action):
        time_step = self._env.step(action)
        return self.add_activation_to_observation(time_step)

    def add_activation_to_observation(self, time_step):
        observation = type(time_step.observation)(time_step.observation)
        self.activated_index = self.sub_tasks.index(self.current_task)
        one_hot_encoding = np.full(len(self.sub_tasks), False, dtype=np.bool_)
        one_hot_encoding[self.activated_index] = True

        observation[self._activation_key] = one_hot_encoding
        return time_step._replace(observation=observation)

    def __getattr__(self, name):
        return getattr(self._env, name)

class SubTaskDecomposition:
    def __init__(self, env, task, sub_tasks):
        self._env = env
        self.task = task
        self.sub_tasks = sub_tasks

    def reset(self, **kwargs):
        raise NotImplementedError

    def step(self, action: int, **kwargs):
        raise NotImplementedError

    def check_success(self):
        raise NotImplementedError

    def check_sub_task_completion(self):
        raise NotImplementedError

    def __getattr__(self, name):
        return getattr(self._env, name)


class SegmentationWrapper(dm_env.Environment):
    def __init__(self,
                 env,
                 render_kwargs=None,
                 segmentation_id=None,
                 init_segmentation_space=True,
                 observation_key='segmentation',
                 presence_key='presence',
                 pixel_thresh=100,
                 prob_drop=0):
        if render_kwargs is None:
            render_kwargs = {}
        self.sub_tasks = env.sub_tasks
        wrapped_observation_spec = env.observation_spec()
        self._observation_spec = wrapped_observation_spec.copy()

        if init_segmentation_space:
            # Extend observation spec.
            pixels = env.render(**render_kwargs)
            pixels_spec = specs.Array(
                shape=(len(self.sub_tasks), *pixels.shape[:2]), dtype=pixels.dtype, name=observation_key)
            self._observation_spec[observation_key] = pixels_spec

        presence_spec = specs.Array(
            shape=(len(self.sub_tasks),), dtype=np.bool_, name=presence_key)
        self._observation_spec[presence_key] = presence_spec

        self._env = env
        self._render_kwargs = render_kwargs
        self.segmentation_id = segmentation_id
        self._observation_key = observation_key
        self._presence_key = presence_key
        self._prob_drop = prob_drop
        self._pixel_thresh = pixel_thresh


    def reset(self):
        time_step = self._env.reset()
        self.inference_state = None
        return self._add_pixel_observation(time_step)

    def step(self, action):
        time_step = self._env.step(action)
        return self._add_pixel_observation(time_step)

    def observation_spec(self):
        return self._observation_spec

    def action_spec(self):
        return self._env.action_spec()

    def _add_pixel_observation(self, time_step):
        observation = type(time_step.observation)(time_step.observation)
        if self._observation_key in observation.keys():
            pixels = observation[self._observation_key]
            segmentation, presence = self.segmentation_2_mask(pixels)
        else:
            pixels = self._env.render(**self._render_kwargs)
            segmentation, presence = self.segmentation_2_mask(pixels)


        observation[self._observation_key] = segmentation
        observation[self._presence_key] = presence
        return time_step._replace(observation=observation)

    def segmentation_2_mask(self, segmentation):
        if len(segmentation.shape) == 3:
            segmentation = segmentation[..., -1]
        masks = []
        presence = []
        for task in self.sub_tasks:
            mask = np.isin(segmentation, self.segmentation_id[task]).astype(segmentation.dtype)

            if self._prob_drop > 0:
                pixels_to_drop = np.random.binomial(1, self._prob_drop,
                                                    mask.shape).astype(mask.dtype)
                mask = mask * (1 - pixels_to_drop)

            masks.append(mask)
            presence.append(np.sum(mask) > self._pixel_thresh)

        masks = np.stack(masks, axis=0)
        presence = np.array(presence)

        return masks, presence

    def __getattr__(self, name):
        return getattr(self._env, name)


class RewardShapingWrapper(dm_env.Environment):
    def __init__(self,
                 env,
                 has_success_metric=False,
                 use_recons_reward=False,
                 segmentation_key='segmentation',
                 pixel_thresh=100):

        self._env = env
        self._has_success_metric = has_success_metric
        self._use_recons_reward = use_recons_reward
        self._segmentation_key = segmentation_key
        self._threshold = pixel_thresh

    def observation_spec(self):
        return self._observation_spec

    def reset(self):
        time_step = self._env.reset()
        return time_step

    def step(self, action):
        time_step = self._env.step(action)
        return self._add_concept_reward(time_step)

    def observation_spec(self):
        return self._observation_spec

    def action_spec(self):
        return self._env.action_spec()

    def _add_concept_reward(self, time_step):
        reward = type(time_step.reward)(time_step.reward)
        observation = type(time_step.observation)(time_step.observation)
        segmentations = observation[self._segmentation_key]
        num_pixels = np.sum(segmentations[self.activated_index])

        if self._use_recons_reward:
            if num_pixels < self._threshold:
                concept_reward = -0.1
            else:
                concept_reward = 0
        else:
            concept_reward = 0

        if self._has_success_metric:
            reward['reward'] += concept_reward
        else:
            reward += concept_reward

        return time_step._replace(reward=reward)

    def __getattr__(self, name):
        return getattr(self._env, name)


def get_env_observation_spec(env):
    if isinstance(env.observation_space, gym.spaces.Dict):
        return specs.BoundedArray(
            shape=env.observation_space["observation"].shape,
            dtype=env.observation_space["observation"].dtype,
            minimum=env.observation_space["observation"].low,
            maximum=env.observation_space["observation"].high,
            name="observation",)
    else:
        return specs.BoundedArray(
            shape=env.observation_space.shape,
            dtype=env.observation_space.dtype,
            minimum=env.observation_space.low,
            maximum=env.observation_space.high,
            name="observation",)


def get_env_action_spec(env):
    return specs.BoundedArray(shape=env.action_space.shape,
                              dtype=env.action_space.dtype,
                              minimum=env.action_space.low,
                              maximum=env.action_space.high,
                              name="action")