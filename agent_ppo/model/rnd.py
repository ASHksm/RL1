#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Random Network Distillation (RND) for exploration.
随机网络蒸馏用于探索。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def make_fc_layer(in_features, out_features):
    fc = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(fc.weight.data)
    nn.init.zeros_(fc.bias.data)
    return fc


class RNDNetwork(nn.Module):
    """RND network with fixed target and trainable predictor.

    RND网络：固定目标网络 + 可训练预测网络。
    """

    def __init__(self, state_dim, hidden_dim=64, output_dim=64):
        super().__init__()

        self.state_dim = state_dim
        self.output_dim = output_dim

        # Target network (fixed random weights) / 目标网络（固定随机权重）
        self.target_network = nn.Sequential(
            make_fc_layer(state_dim, hidden_dim),
            nn.ReLU(),
            make_fc_layer(hidden_dim, output_dim),
        )

        # Predictor network (trainable) / 预测网络（可训练）
        self.predictor_network = nn.Sequential(
            make_fc_layer(state_dim, hidden_dim),
            nn.ReLU(),
            make_fc_layer(hidden_dim, output_dim),
        )

        # Freeze target network / 冻结目标网络
        for param in self.target_network.parameters():
            param.requires_grad = False

    def forward(self, state):
        target_output = self.target_network(state)
        pred_output = self.predictor_network(state)
        return target_output, pred_output

    def get_intrinsic_reward(self, state):
        """Calculate intrinsic reward based on prediction error.

        基于预测误差计算内在奖励。
        """
        with torch.no_grad():
            target_output, pred_output = self.forward(state)
            prediction_error = F.mse_loss(pred_output, target_output, reduction='none')
            intrinsic_reward = prediction_error.mean(dim=-1)
        return intrinsic_reward


class ForkDetector:
    """Detect fork positions in the map.

    检测地图中的岔路口位置。
    """

    def __init__(self):
        self.visited_positions = set()
        self.dead_end_positions = set()

    def detect_fork(self, hero_pos, map_info, legal_actions):
        """Detect if current position is a fork.

        检测当前位置是否为岔路口。
        """
        if map_info is None or len(map_info) == 0:
            return False, []

        hero_x, hero_z = int(hero_pos["x"]), int(hero_pos["z"])
        if not (0 <= hero_x < len(map_info[0]) and 0 <= hero_z < len(map_info)):
            return False, []

        # Count valid directions / 统计有效方向
        valid_directions = []
        directions = [
            (0, -1),  # 上
            (0, 1),   # 下
            (-1, 0),  # 左
            (1, 0),   # 右
            (-1, -1), # 左上
            (-1, 1),  # 左下
            (1, -1),  # 右上
            (1, 1),   # 右下
        ]

        for i, (dx, dz) in enumerate(directions):
            if i < len(legal_actions) and legal_actions[i] == 1:
                nx, nz = hero_x + dx, hero_z + dz
                if 0 <= nx < len(map_info[0]) and 0 <= nz < len(map_info):
                    if map_info[nz][nx] == 0:
                        valid_directions.append(i)

        # Fork: at least 2 valid directions / 岔路口：至少2个有效方向
        is_fork = len(valid_directions) >= 2
        return is_fork, valid_directions

    def check_dead_end(self, hero_pos, map_info, legal_actions):
        """Check if current position is a dead end.

        检测当前位置是否为死胡同。
        """
        if map_info is None or len(map_info) == 0:
            return False

        hero_x, hero_z = int(hero_pos["x"]), int(hero_pos["z"])
        if not (0 <= hero_x < len(map_info[0]) and 0 <= hero_z < len(map_info)):
            return False

        # Count valid directions / 统计有效方向
        valid_count = 0
        directions = [
            (0, -1), (0, 1), (-1, 0), (1, 0),
            (-1, -1), (-1, 1), (1, -1), (1, 1),
        ]

        for i, (dx, dz) in enumerate(directions):
            if i < len(legal_actions) and legal_actions[i] == 1:
                nx, nz = hero_x + dx, hero_z + dz
                if 0 <= nx < len(map_info[0]) and 0 <= nz < len(map_info):
                    if map_info[nz][nx] == 0:
                        valid_count += 1

        # Dead end: only 1 valid direction / 死胡同：只有1个有效方向
        is_dead_end = valid_count == 1
        return is_dead_end


class RNDStateEncoder:
    """Encode fork state for RND.

    为RND编码岔路口状态。
    """

    def __init__(self):
        pass

    def encode_fork_state(self, hero_pos, map_info, legal_actions, monster_feats, last_dist_to_obstacle):
        """Encode fork state into vector.

        将岔路口状态编码为向量。
        """
        hero_x, hero_z = hero_pos["x"], hero_pos["z"]
        hero_x_norm = hero_x / 128.0
        hero_z_norm = hero_z / 128.0

        # Valid directions (8D) / 有效方向
        valid_dirs = [float(legal_actions[i] if i < len(legal_actions) else 0) for i in range(8)]

        # Local features: distance to nearest obstacle / 局部特征：到最近障碍物的距离
        dist_to_obstacle = last_dist_to_obstacle / 3.0

        # Monster distance (normalized) / 怪物距离（归一化）
        min_monster_dist = 1.0
        for m_feat in monster_feats:
            if m_feat[0] > 0:
                min_monster_dist = min(min_monster_dist, m_feat[4])

        state_vector = np.array([
            hero_x_norm,
            hero_z_norm,
            dist_to_obstacle,
            min_monster_dist,
        ] + valid_dirs, dtype=np.float32)

        return state_vector
