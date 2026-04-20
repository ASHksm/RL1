#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
CNN model for map feature processing.
地图特征处理的CNN模型。
"""

import torch
import torch.nn as nn
import numpy as np


def make_conv_layer(in_channels, out_channels, kernel_size, stride=1, padding=0):
    """Create a convolution layer with orthogonal initialization.
    
    创建正交初始化的卷积层。
    """
    conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
    nn.init.orthogonal_(conv.weight.data)
    nn.init.zeros_(conv.bias.data)
    return conv


def make_fc_layer(in_features, out_features):
    """Create a linear layer with orthogonal initialization.
    
    创建正交初始化的线性层。
    """
    fc = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(fc.weight.data)
    nn.init.zeros_(fc.bias.data)
    return fc


class MapCNN(nn.Module):
    """CNN for processing 21x21 map features.
    
    处理21×21地图特征的CNN网络。
    """
    
    def __init__(self):
        super().__init__()
        
        # CNN layers for map feature extraction
        self.cnn = nn.Sequential(
            # Input: (1, 21, 21)
            make_conv_layer(1, 16, 3, stride=1, padding=1),
            nn.ReLU(),
            # Output: (16, 21, 21)
            
            make_conv_layer(16, 32, 3, stride=1, padding=1),
            nn.ReLU(),
            # Output: (32, 21, 21)
            
            nn.MaxPool2d(2, stride=2),
            # Output: (32, 10, 10)
            
            make_conv_layer(32, 64, 3, stride=1, padding=1),
            nn.ReLU(),
            # Output: (64, 10, 10)
            
            nn.AdaptiveAvgPool2d((1, 1)),
            # Output: (64, 1, 1)
        )
        
        # Fully connected layer for feature fusion
        self.fc = make_fc_layer(64, 32)
    
    def forward(self, map_features):
        """Forward pass of MapCNN.
        
        Args:
            map_features: Map features of shape (batch_size, 441) - flattened 21x21 map
        
        Returns:
            Processed map features of shape (batch_size, 32)
        """
        # Reshape flattened map to 2D
        batch_size = map_features.shape[0]
        map_2d = map_features.view(batch_size, 1, 21, 21)
        
        # CNN processing
        cnn_out = self.cnn(map_2d)
        
        # Flatten CNN output
        cnn_flat = cnn_out.view(batch_size, -1)
        
        # Final feature extraction
        map_embedding = self.fc(cnn_flat)
        
        return map_embedding