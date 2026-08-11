# This code is adapted from plan-seq-learn (https://github.com/mihdalal/planseqlearn)

from environment.wrappers import *
import robosuite as suite
import cv2


SEGMENTATION_ID = {'cubeA': [84.]}

class Robosuite_Wrapper(dm_env.Environment):
    def __init__(
        self,
        env: str,
        camera_name,
        discount=1.0,
            reward_scaling=1.
    ):
        self.discount = discount
        self._env = env

        self._reset_next_step = True
        self.current_step = 0
        self.episode_total_score = 0
        self._observation_spec = None
        self._action_spec = None
        self.camera_name = camera_name
        self.reward_scaling = reward_scaling

        self.add_cameras()

    def reset(self, **kwargs) -> dm_env.TimeStep:
        self._reset_next_step = False
        self.current_step = 0
        self.episode_total_score = 0
        observation = self._env.reset(**kwargs)
        observation = {'pixels': observation[f'{self.camera_name}_image'],
                        'depth': observation[f'{self.camera_name}_depth'][..., 0],
                        'segmentation': observation[f'{self.camera_name}_segmentation_element'][..., 0]}
        self.current_step += 1
        return dm_env.restart(observation)

    def step(self, action: int, **kwargs) -> dm_env.TimeStep:
        if self._reset_next_step:
            return self.reset()

        observation, reward, done, info = self._env.step(action)
        self.current_step += 1
        observation = {'pixels': observation[f'{self.camera_name}_image'],
                        'depth': observation[f'{self.camera_name}_depth'][..., 0],
                        'segmentation': observation[f'{self.camera_name}_segmentation_element'][..., 0]}

        success = self.check_success()
        reward_dict = {"reward": self.reward_scaling * reward, "success": success, **info}

        if done or success:
            self._reset_next_step = True
            return dm_env.truncation(reward_dict, observation, self.discount)

        return dm_env.transition(reward_dict, observation, self.discount)

    def add_cameras(self):
        self.cam_sensor = []
        for cam_name in ["frontview", 'robot0_eye_in_hand']:
            cam_sensors, _ = self._create_camera_sensors(
                cam_name,
                cam_w=480,
                cam_h=368,
                cam_d=False,
                cam_segs=None,
                modality="image")
            self.cam_sensor.append(cam_sensors)

    def render(self, camera_name=None, height=None, width=None):
        if camera_name == 'track':
            im = self.cam_sensor[0][0](None)
        else:
            im = self.cam_sensor[1][0](None)
        im = cv2.flip(im, 0)
        return im

    def observation_spec(self) -> specs.BoundedArray:
        if self._observation_spec is not None:
            return self._observation_spec

        spec = self._env.observation_spec()
        self._observation_spec = collections.OrderedDict()
        images_spec = spec[f'{self.camera_name}_image']
        depth_spec = spec[f'{self.camera_name}_depth']
        segmentation_spec = spec[f'{self.camera_name}_segmentation_element']
        self._observation_spec['pixels'] = specs.Array(shape=images_spec.shape, dtype=images_spec.dtype, name='pixels')
        self._observation_spec['depth'] = specs.Array(shape=depth_spec.shape[:-1], dtype=depth_spec.dtype, name='depth')
        self._observation_spec['segmentation'] = specs.Array(shape=[len(self.sub_tasks), *segmentation_spec.shape[:-1]], dtype=segmentation_spec.dtype, name='segmentation')
        return self._observation_spec

    def action_spec(self) -> specs.BoundedArray:
        if self._action_spec is not None:
            return self._action_spec
        spec = specs.BoundedArray(
            shape=self._env.action_spec[0].shape,
            dtype=self._env.action_spec[0].dtype,
            minimum=self._env.action_spec[0],
            maximum=self._env.action_spec[1],
            name="action",
        )
        self._action_spec = spec
        return self._action_spec

    def __getattr__(self, name):
        return getattr(self._env, name)


class TaskWrapper(SubTaskDecomposition):
    def __init__(self, env, task, sub_tasks):
        super().__init__(env, task, sub_tasks)

    def reset(self, **kwargs):
        self.current_task = self.sub_tasks[0]
        observation = self._env.reset(**kwargs)
        return observation

    def step(self, action: int, **kwargs):
        observation, reward, done, info = self._env.step(action)
        return observation, reward, done, info

    def check_success(self):
        success = self._env._check_success()
        return success

    def __getattr__(self, name):
        return getattr(self._env, name)


def make_robosuite(frame_stack,
                 action_repeat,
                 task='Stack',
                 sub_tasks=['cubeA'],
                 camera_name='robot0_eye_in_hand',
                 pixel_thresh=500,
                 noisy_mask_drop=0.,
                 has_success_metric=False,
                 use_recons_reward=False,
                 reward_scaling=1.):
    
    controller_configs = dict(
            type="OSC_POSE",
            input_max=1,
            input_min=-1,
            output_max=[0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
            output_min=[-0.05, -0.05, -0.05, -0.5, -0.5, -0.5],
            kp=150,
            damping=1,
            impedance_mode="fixed",
            kp_limits=[0, 300],
            damping_limits=[0, 10],
            position_limits=None,
            orientation_limits=None,
            uncouple_pos_ori=True,
            control_delta=True,
            interpolation=None,
            ramp_ratio=0.2,
        )

    env = suite.make(
        env_name=task,
        robots="Panda",
        controller_configs=controller_configs,
        has_renderer=True,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        use_object_obs=False,
        render_camera=camera_name,
        horizon=200,
        reward_scale=1.0,
        reward_shaping=False,
        camera_names='all-eye_in_hand',
        camera_depths=True,
        camera_segmentations=['element'],
        hard_reset=False,
        renderer='mujoco',
        camera_heights=84,
        camera_widths=84)

    _ = env.reset()
    env = TaskWrapper(env, task, sub_tasks)
    env = Robosuite_Wrapper(env, camera_name, reward_scaling=reward_scaling)
    env = ActionDTypeWrapper(env, np.float32)
    env = ActionRepeatWrapper(env,
                              action_repeat,
                              has_success_metric=has_success_metric)
    env = ActionScaleWrapper(env, minimum=-1.0, maximum=+1.0)

    rgb_key = "pixels"
    segmentation_key = "segmentation"
    presence_key = 'presence'
    activation_key = 'activation'

    env = SegmentationWrapper(env,
                              segmentation_id=SEGMENTATION_ID,
                              init_segmentation_space=False,
                              observation_key=segmentation_key,
                              presence_key=presence_key,
                              pixel_thresh=pixel_thresh,
                              prob_drop=noisy_mask_drop
                              )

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


