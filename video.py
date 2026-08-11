# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import cv2
import imageio
import numpy as np
import torch


class VideoRecorder:
    def __init__(self, root_dir, height=256, width=256, fps=10):
        if root_dir is not None:
            self.save_dir = root_dir / 'eval_video'
            self.save_dir.mkdir(exist_ok=True)
        else:
            self.save_dir = None

        self.height = height
        self.width = width
        self.fps = fps
        self.frames = []

    def init(self, env, enabled=True, camera_name=None):
        self.frames = []
        self.enabled = self.save_dir is not None and enabled
        self.record(env, camera_name, reward=0)

    def record(self, env, camera_name=None, reward=None):
        if self.enabled:
            if hasattr(env, 'physics'):
                frame = env.physics.render(height=self.height,
                                           width=self.width,
                                           camera_id=0)
            else:
                frame = env.render(camera_name=camera_name,
                                   height=self.height,
                                   width=self.width)
            frame = np.ascontiguousarray(frame)
            frame = frame.copy()

            self.frames.append(frame)

    def save(self, file_name):
        if self.enabled:
            path = self.save_dir / file_name
            imageio.mimsave(str(path), self.frames, fps=self.fps)

class MaskRecorder:
    def __init__(self, root_dir, fps=10):
        if root_dir is not None:
            self.save_dir = root_dir / 'eval_video'
            self.save_dir.mkdir(exist_ok=True)
        else:
            self.save_dir = None

        self.fps = fps

    def init(self, mask, enabled=True):
        self.frames = []
        self.enabled = self.save_dir is not None and enabled
        self.record(mask)

    def record(self, mask):
        if self.enabled:
            mask = mask[0][-1]
            self.frames.append(mask)

    def save(self, file_name):
        if self.enabled:
            path = self.save_dir / (file_name)
            imageio.mimsave(str(path), self.frames, fps=self.fps)


class TrainVideoRecorder:
    def __init__(self, root_dir, render_size=256, fps=20):
        if root_dir is not None:
            self.save_dir = root_dir / 'train_video'
            self.save_dir.mkdir(exist_ok=True)
        else:
            self.save_dir = None

        self.render_size = render_size
        self.fps = fps
        self.frames = []

    def init(self, obs, enabled=True):
        self.frames = []
        self.enabled = self.save_dir is not None and enabled
        self.record(obs)

    def record(self, obs):
        if self.enabled:
            frame = cv2.resize(obs[-3:].transpose(1, 2, 0),
                               dsize=(self.render_size, self.render_size),
                               interpolation=cv2.INTER_CUBIC)
            self.frames.append(frame)

    def save(self, file_name):
        if self.enabled:
            path = self.save_dir / file_name
            imageio.mimsave(str(path), self.frames, fps=self.fps)
