#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Neural network model for Gorge Chase PPO.
峡谷追猎 PPO 神经网络模型。
"""

import torch
import torch.nn as nn
import numpy as np

from agent_ppo.conf.conf import Config
from agent_ppo.model.map_cnn import MapCNN


def make_fc_layer(in_features, out_features):
    """Create a linear layer with orthogonal initialization.

    创建正交初始化的线性层。
    """
    fc = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(fc.weight.data)
    nn.init.zeros_(fc.bias.data)
    return fc


class Model(nn.Module):
    """Single MLP backbone + Actor/Critic dual heads with CNN for map features.

    单 MLP 骨干 + Actor/Critic 双头，包含地图特征CNN处理。
    """

    def __init__(self, device=None):
        super().__init__()
        self.model_name = "gorge_chase_cnn"
        self.device = device

        # Feature dimensions
        hero_feat_dim = 4
        monster_feat_dim = 5 * 2  # 2 monsters
        map_feat_dim = 441  # 21x21 map
        legal_action_dim = 8
        progress_feat_dim = 2
        path_planning_dim = 8
        
        # CNN for map features
        self.map_cnn = MapCNN()
        map_embedding_dim = 32
        
        # Combined input dimension
        non_map_dim = hero_feat_dim + monster_feat_dim + legal_action_dim + progress_feat_dim + path_planning_dim
        input_dim = non_map_dim + map_embedding_dim
        
        hidden_dim = 128
        mid_dim = 64
        action_num = Config.ACTION_NUM
        value_num = Config.VALUE_NUM

        # Shared backbone / 共享骨干网络
        self.backbone = nn.Sequential(
            make_fc_layer(input_dim, hidden_dim),
            nn.ReLU(),
            make_fc_layer(hidden_dim, mid_dim),
            nn.ReLU(),
        )

        # Actor head / 策略头
        self.actor_head = make_fc_layer(mid_dim, action_num)

        # Critic head / 价值头
        self.critic_head = make_fc_layer(mid_dim, value_num)

    def forward(self, obs, inference=False):
        # Split observation into different parts
        # obs shape: (batch_size, 4 + 5*2 + 441 + 8 + 2 + 8) = (batch_size, 465)
        batch_size = obs.shape[0]
        
        # Extract different features
        hero_feat = obs[:, :4]
        monster_feat = obs[:, 4:14]  # 5 features * 2 monsters
        map_feat = obs[:, 14:455]    # 441 map features
        legal_action = obs[:, 455:463]  # 8 legal actions
        progress_feat = obs[:, 463:465]  # 2 progress features
        path_planning_feat = obs[:, 465:473]  # 8 path planning features
        
        # Process map features with CNN
        map_embedding = self.map_cnn(map_feat)
        
        # Concatenate all features
        combined_features = torch.cat([
            hero_feat,
            monster_feat,
            map_embedding,
            legal_action,
            progress_feat,
            path_planning_feat
        ], dim=1)
        
        # Backbone processing
        hidden = self.backbone(combined_features)
        logits = self.actor_head(hidden)
        value = self.critic_head(hidden)
        return logits, value

    def set_train_mode(self):
        self.train()

    def set_eval_mode(self):
        self.eval()
