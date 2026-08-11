# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import torch
import torch.nn as nn
import torch.nn.functional as F

import utils
from cem import CEMEncoder


class RandomShiftsAug(nn.Module):
    def __init__(self, pad):
        super().__init__()
        self.pad = pad
        self.last_shift = None

    def forward(self, x, repeat_last=False):
        original_shape = x.shape
        if len(original_shape) == 5:
            n, o, t, h, w = original_shape
            x = x.reshape(n, -1, h, w)
        else:
            n, _, h, w = original_shape
        assert h == w
        padding = tuple([self.pad] * 4)
        x = F.pad(x, padding, "replicate")
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(-1.0 + eps,
                                1.0 - eps,
                                h + 2 * self.pad,
                                device=x.device,
                                dtype=x.dtype)[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(n, 1, 1, 1)

        if repeat_last:
            shift = self.last_shift
        else:
            shift = torch.randint(0,
                                  2 * self.pad + 1,
                                  size=(n, 1, 1, 2),
                                  device=x.device,
                                  dtype=x.dtype)
            shift *= 2.0 / (h + 2 * self.pad)
            self.last_shift = shift

        grid = base_grid + shift
        aug_x = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
        aug_x = aug_x.reshape(*original_shape)
        return aug_x


class Actor(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim):
        super().__init__()

        self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
                                   nn.LayerNorm(feature_dim), nn.Tanh())

        self.policy = nn.Sequential(nn.Linear(feature_dim, hidden_dim),
                                    nn.ReLU(inplace=True),
                                    nn.Linear(hidden_dim, hidden_dim),
                                    nn.ReLU(inplace=True),
                                    nn.Linear(hidden_dim, action_shape[0]))

        self.apply(utils.weight_init)

    def forward(self, obs, std):
        h = self.trunk(obs)

        mu = self.policy(h)
        mu = torch.tanh(mu)
        std = torch.ones_like(mu) * std

        dist = utils.TruncatedNormal(mu, std)
        return dist


class Critic(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim):
        super().__init__()

        self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
                                   nn.LayerNorm(feature_dim), nn.Tanh())

        self.Q1 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))

        self.Q2 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))

        self.apply(utils.weight_init)

    def forward(self, obs, action):
        h = self.trunk(obs)
        h_action = torch.cat([h, action], dim=-1)
        q1 = self.Q1(h_action)
        q2 = self.Q2(h_action)

        return q1, q2

class MaskPredictor(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 output_act=nn.Identity(),
                 repr_dim=None):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.output_act = output_act

        if repr_dim is None:
            self.projection = nn.Identity()
        else:
            self.projection = nn.Sequential(
                nn.Linear(repr_dim, in_channels * 35 * 35), nn.ReLU())

        self.transpose_convnet = nn.Sequential(
            nn.ConvTranspose2d(16, 32, 3, 1),  # 37 x 37
            nn.ReLU(),
            nn.ConvTranspose2d(32, 32, 3, 1),  # 39 x 39
            nn.ReLU(),
            nn.ConvTranspose2d(32, 32, 3, 1),  # 41 x 41
            nn.ReLU(),
            nn.ConvTranspose2d(32, out_channels, 3, 2, 0, 1))

        self.apply(utils.weight_init)

    def forward(self, x):
        # [batch, object num, dim]
        B, N, C = x.shape
        out = self.projection(x)
        out = out.view(B * N, self.in_channels, 35, 35)
        out = self.transpose_convnet(out)
        out = self.output_act(out)
        out = out.reshape(B, N, *out.shape[1:]) # [B, N, C, H, W]
        return out


class DrQV2Agent:
    def __init__(self, obs_shape, action_shape, device, lr, feature_dim,
                 hidden_dim, critic_target_tau, num_expl_steps, update_every_steps, stddev_schedule,
                 stddev_clip, use_tb, task, mask_pred_coeff, use_concept, use_recons_reward):
        self.device = device
        self.critic_target_tau = critic_target_tau
        self.update_every_steps = update_every_steps
        self.use_tb = use_tb
        self.num_expl_steps = num_expl_steps
        self.stddev_schedule = stddev_schedule
        self.stddev_clip = stddev_clip
        self.mask_pred_coeff = mask_pred_coeff
        self.use_concept = use_concept
        self.use_recons_reward = use_recons_reward

        # models

        self.concept_model = CEMEncoder(obs_shape, len(task)).to(device)

        self.mask_predictor = MaskPredictor(in_channels=16,
                                            out_channels=obs_shape[0] // 3,
                                            output_act=nn.Sigmoid()).to(device)

        self.repr_dim = self.concept_model.repr_dim
        self.actor = Actor(self.repr_dim, action_shape, feature_dim,
                           hidden_dim).to(device)
        self.critic = Critic(self.repr_dim, action_shape, feature_dim,
                             hidden_dim).to(device)
        self.critic_target = Critic(self.repr_dim, action_shape,
                                    feature_dim, hidden_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.mask_loss_fn = nn.BCELoss(reduction='none')

        # optimizers
        self.concept_model_opt = torch.optim.Adam(self.concept_model.parameters(), lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.mask_opt = torch.optim.Adam(self.mask_predictor.parameters(), lr=lr)

        # data augmentation
        self.aug = RandomShiftsAug(pad=4)
        self.train()
        self.critic_target.train()

    def train(self, training=True):
        self.training = training
        self.actor.train(training)
        self.critic.train(training)
        self.concept_model.train(training)
        self.mask_predictor.train(training)

    def act(self, obs, step, eval_mode):
        rgb_imgs = obs['pixels']
        presence = obs['presence']
        activation = obs['activation']
        gt_masks = obs['segmentation']
        rgb_imgs = torch.as_tensor(rgb_imgs, device=self.device).unsqueeze(0) # [1, action_repeat * 3, height, width]
        presence = torch.as_tensor(presence, device=self.device).unsqueeze(0) # [1, object_num, ] Boolean
        activation = torch.as_tensor(activation, device=self.device).unsqueeze(0) # [1, object_num, ] Boolean

        concept_embeddings, _ = self.concept_model(rgb_imgs, presence, activation)

        stddev = utils.schedule(self.stddev_schedule, step)
        dist = self.actor(concept_embeddings, stddev)
        if eval_mode:
            action = dist.mean
        else:
            action = dist.sample(clip=None)
            if step < self.num_expl_steps:
                action.uniform_(-1.0, 1.0)
        return action.float().cpu().numpy()[0]

    def calc_reconstruction_reward(self, last_observation, current_observation):
        if self.use_recons_reward:
            with torch.no_grad():
                rgb_imgs = current_observation['pixels']
                masks = current_observation['segmentation']
                activation = last_observation['activation']
                presence = current_observation['presence']

                rgb_imgs = torch.as_tensor(rgb_imgs, device=self.device).unsqueeze(0)  # [batch, 3 * t, height, width]
                masks = torch.as_tensor(masks, device=self.device).unsqueeze(0)  # [batch, object_num, t, height, width]
                activation = torch.as_tensor(activation, device=self.device).unsqueeze(0)  # [batch, obj_num]
                presence = torch.as_tensor(presence, device=self.device).unsqueeze(0)  # [batch, obj_num]

                _, positive_embeddings = self.concept_model(rgb_imgs, presence, activation)
                reconstructed_masks = self.mask_predictor(positive_embeddings)  # [batch, object_num, t, height, width]

                t, h, w = masks.shape[-3:]

                activation = activation.reshape(*activation.shape, 1, 1, 1)  # [batch, object_num, 1, 1]
                activation = activation.repeat(1, 1, t, h, w)  # [batch, object_num, t, H, W]

                presence = presence.reshape(*presence.shape, 1, 1, 1)  # [batch, object_num, 1, 1]
                presence = presence.repeat(1, 1, t, h, w)  # [batch, object_num, t, H, W]

                recons_loss = self.mask_loss_fn(reconstructed_masks.float(), masks.float())
                recons_reward = 0.1 * torch.clamp((recons_loss * presence * activation).sum() / (t * h * w), 0, 1)

            return recons_reward.item()
        else:
            return 0

    def update_critic(self, obs, action, reward, discount, next_obs, step, presence, activation, masks, positive_embeddings=None):
        metrics = dict()

        if self.use_concept:
            reconstructed_masks = self.mask_predictor(positive_embeddings) # [batch_size, object_num, t, h, w]
            recons_loss = self.mask_loss_fn(reconstructed_masks.float(), masks.float())

            recons_loss = recons_loss.reshape(recons_loss.shape[0] * recons_loss.shape[1], -1).sum(dim=-1)
            activation = activation.reshape(-1)
            recons_loss = (recons_loss * activation).sum() / activation.sum()
        else:
            recons_loss = 0

        with torch.no_grad():
            stddev = utils.schedule(self.stddev_schedule, step)
            dist = self.actor(next_obs, stddev)
            next_action = dist.sample(clip=self.stddev_clip)
            target_Q1, target_Q2 = self.critic_target(next_obs, next_action)
            target_V = torch.min(target_Q1, target_Q2)
            target_Q = reward + (discount * target_V)

        Q1, Q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(Q1, target_Q) + F.mse_loss(Q2, target_Q)
        critic_loss = critic_loss + self.mask_pred_coeff * recons_loss

        if self.use_tb:
            metrics['critic_target_q'] = target_Q.mean().item()
            metrics['critic_q1'] = Q1.mean().item()
            metrics['critic_q2'] = Q2.mean().item()
            metrics['critic_loss'] = critic_loss.item()
            if recons_loss != 0:
                metrics['recons_loss'] = recons_loss.mean().item()

        # optimize encoder and critic
        self.critic_opt.zero_grad(set_to_none=True)
        self.concept_model_opt.zero_grad(set_to_none=True)
        self.mask_opt.zero_grad(set_to_none=True)
        critic_loss.backward()

        self.critic_opt.step()
        self.concept_model_opt.step()
        self.mask_opt.step()

        return metrics

    def update_actor(self, obs, step):
        metrics = dict()

        stddev = utils.schedule(self.stddev_schedule, step)
        dist = self.actor(obs, stddev)
        action = dist.sample(clip=self.stddev_clip)
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        Q1, Q2 = self.critic(obs, action)
        Q = torch.min(Q1, Q2)

        actor_loss = -Q.mean()

        # optimize actor
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        if self.use_tb:
            metrics['actor_loss'] = actor_loss.item()
            metrics['actor_logprob'] = log_prob.mean().item()
            metrics['actor_ent'] = dist.entropy().sum(dim=-1).mean().item()

        return metrics

    def update(self, replay_iter, step):
        metrics = dict()

        if step % self.update_every_steps != 0:
            return metrics

        batch = next(replay_iter)
        obs, action, reward, discount, next_obs = batch
        rgb_imgs = obs['pixels']
        presence = obs['presence']
        activation = obs['activation']
        masks = obs['segmentation']

        next_rgb_imgs = next_obs['pixels']
        next_presence = next_obs['presence']
        next_activation = next_obs['activation']
        next_masks = next_obs['segmentation']

        batch = (rgb_imgs, next_rgb_imgs, presence, next_presence,
                 activation, next_activation, masks, next_masks, action, reward, discount)

        (rgb_imgs, next_rgb_imgs, presence, next_presence,
         activation, next_activation, masks, next_masks, action, reward, discount) = utils.to_torch(
            batch, self.device)

        # augment
        rgb_imgs = self.aug(rgb_imgs.float())
        masks = self.aug(masks.float(), repeat_last=True)
        next_rgb_imgs = self.aug(next_rgb_imgs.float())

        concept_embeddings, positive_embeddings = self.concept_model(rgb_imgs, presence, activation)

        with torch.no_grad():
            next_concept_embeddings, _ = self.concept_model(next_rgb_imgs, next_presence, next_activation)

        if self.use_tb:
            metrics['batch_reward'] = reward.mean().item()

        # update critic
        metrics.update(
            self.update_critic(concept_embeddings, action, reward, discount, next_concept_embeddings, step, presence, activation, masks, positive_embeddings))

        metrics.update(self.update_actor(concept_embeddings.detach(), step))

        # update critic target
        utils.soft_update_params(self.critic, self.critic_target,
                                 self.critic_target_tau)

        return metrics
