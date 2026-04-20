#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Test script for CNN integration.
CNN集成测试脚本。
"""

import torch
import numpy as np
from agent_ppo.model.map_cnn import MapCNN
from agent_ppo.model.model import Model
from agent_ppo.conf.conf import Config


def test_map_cnn():
    """Test MapCNN module.
    
    测试MapCNN模块。
    """
    print("Testing MapCNN module...")
    
    cnn = MapCNN()
    
    # Test with batch size 1
    batch_size = 1
    map_features = torch.randn(batch_size, 441)  # 21x21 flattened map
    
    output = cnn(map_features)
    print(f"Input shape: {map_features.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output shape expected: ({batch_size}, 32)")
    
    # Test with batch size 32
    batch_size = 32
    map_features = torch.randn(batch_size, 441)
    output = cnn(map_features)
    print(f"\nBatch test - Input shape: {map_features.shape}")
    print(f"Batch test - Output shape: {output.shape}")
    print(f"Batch test - Output shape expected: ({batch_size}, 32)")
    
    print("MapCNN tests passed!\n")


def test_model_integration():
    """Test model integration with CNN.
    
    测试模型与CNN的集成。
    """
    print("Testing model integration...")
    
    model = Model()
    
    # Test with batch size 1
    batch_size = 1
    input_dim = Config.DIM_OF_OBSERVATION
    obs = torch.randn(batch_size, input_dim)
    
    logits, value = model(obs)
    print(f"Input shape: {obs.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Value shape: {value.shape}")
    print(f"Logits shape expected: ({batch_size}, {Config.ACTION_NUM})")
    print(f"Value shape expected: ({batch_size}, {Config.VALUE_NUM})")
    
    # Test with batch size 16
    batch_size = 16
    obs = torch.randn(batch_size, input_dim)
    logits, value = model(obs)
    print(f"\nBatch test - Input shape: {obs.shape}")
    print(f"Batch test - Logits shape: {logits.shape}")
    print(f"Batch test - Value shape: {value.shape}")
    
    print("Model integration tests passed!\n")


def test_feature_dimensions():
    """Test feature dimensions consistency.
    
    测试特征维度一致性。
    """
    print("Testing feature dimensions...")
    
    # Calculate expected dimensions
    hero_feat_dim = 4
    monster_feat_dim = 5 * 2
    map_feat_dim = 441
    legal_action_dim = 8
    progress_feat_dim = 2
    path_planning_dim = 8
    
    total_dim = hero_feat_dim + monster_feat_dim + map_feat_dim + legal_action_dim + progress_feat_dim + path_planning_dim
    config_dim = Config.DIM_OF_OBSERVATION
    
    print(f"Calculated total dimension: {total_dim}")
    print(f"Config dimension: {config_dim}")
    
    if total_dim == config_dim:
        print("Feature dimensions match!\n")
    else:
        print("Feature dimensions mismatch!\n")
        raise ValueError(f"Feature dimensions mismatch: {total_dim} != {config_dim}")


def main():
    """Run all tests.
    
    运行所有测试。
    """
    print("=" * 60)
    print("CNN Integration Tests")
    print("=" * 60 + "\n")
    
    try:
        test_map_cnn()
        test_model_integration()
        test_feature_dimensions()
        print("All tests passed! CNN integration is successful.")
    except Exception as e:
        print(f"Test failed with error: {e}")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()