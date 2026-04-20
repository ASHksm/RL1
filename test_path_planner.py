#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Test script for path planning module.
路径规划模块测试脚本。
"""

import numpy as np
import time
from agent_ppo.feature.path_planner import (
    LocalPathPlanner, 
    GlobalMapMemory, 
    GoalOrientedPlanner
)


def test_local_path_planner():
    """Test local path planner.
    
    测试局部路径规划器。
    """
    print("Testing LocalPathPlanner...")
    
    planner = LocalPathPlanner()
    
    # Create a simple test map (21x21)
    map_info = np.zeros((21, 21), dtype=np.int8)
    
    # Add some obstacles
    map_info[5:16, 10:11] = 1  # Vertical wall
    
    # Test case 1: Clear path
    start = (5, 5)
    goal = (5, 15)
    direction = planner.plan_path(start, goal, map_info)
    print(f"Test 1 - Clear path: {direction} (expected: 1 or 3)")
    
    # Test case 2: Path with obstacle
    start = (5, 5)
    goal = (5, 15)
    direction = planner.plan_path(start, goal, map_info)
    print(f"Test 2 - Path with obstacle: {direction} (expected: go around obstacle)")
    
    # Test case 3: Goal is obstacle
    start = (5, 5)
    goal = (10, 10)  # Obstacle
    direction = planner.plan_path(start, goal, map_info)
    print(f"Test 3 - Goal is obstacle: {direction} (expected: -1)")
    
    print("LocalPathPlanner tests completed.\n")


def test_global_map_memory():
    """Test global map memory.
    
    测试全局地图记忆。
    """
    print("Testing GlobalMapMemory...")
    
    global_map = GlobalMapMemory()
    
    # Simulate hero movement
    hero_pos = {"x": 50.0, "z": 50.0}
    map_info = np.zeros((21, 21), dtype=np.int8)
    chests = [
        {"pos": {"x": 55.0, "z": 55.0}, "is_collected": 0},
        {"pos": {"x": 60.0, "z": 60.0}, "is_collected": 0},
    ]
    buffs = [
        {"pos": {"x": 45.0, "z": 45.0}, "is_collected": 0},
    ]
    
    # Update map
    global_map.update_map(hero_pos, map_info, chests, buffs)
    
    # Test nearest goal
    nearest_chest = global_map.get_nearest_goal(hero_pos, "chest")
    print(f"Nearest chest: {nearest_chest} (expected: (55, 55))")
    
    nearest_buff = global_map.get_nearest_goal(hero_pos, "buff")
    print(f"Nearest buff: {nearest_buff} (expected: (45, 45))")
    
    # Test remove goal
    global_map.remove_goal((55, 55))
    nearest_chest = global_map.get_nearest_goal(hero_pos, "chest")
    print(f"After removal, nearest chest: {nearest_chest} (expected: (60, 60))")
    
    print("GlobalMapMemory tests completed.\n")


def test_goal_oriented_planner():
    """Test goal-oriented planner.
    
    测试目标导向规划器。
    """
    print("Testing GoalOrientedPlanner...")
    
    planner = GoalOrientedPlanner()
    
    # Test case 1: Plan to chest
    hero_pos = {"x": 50.0, "z": 50.0}
    map_info = np.zeros((21, 21), dtype=np.int8)
    chests = [
        {"pos": {"x": 55.0, "z": 55.0}, "is_collected": 0},
    ]
    buffs = []
    monsters = []
    
    direction = planner.plan(hero_pos, map_info, chests, buffs, monsters)
    print(f"Test 1 - Plan to chest: {direction} (expected: direction towards (55, 55))")
    
    # Test case 2: Plan to buff
    hero_pos = {"x": 50.0, "z": 50.0}
    chests = []
    buffs = [
        {"pos": {"x": 45.0, "z": 45.0}, "is_collected": 0},
    ]
    
    direction = planner.plan(hero_pos, map_info, chests, buffs, monsters)
    print(f"Test 2 - Plan to buff: {direction} (expected: direction towards (45, 45))")
    
    # Test case 3: No goals, find safe direction
    hero_pos = {"x": 50.0, "z": 50.0}
    chests = []
    buffs = []
    
    direction = planner.plan(hero_pos, map_info, chests, buffs, monsters)
    print(f"Test 3 - No goals: {direction} (expected: safe direction)")
    
    print("GoalOrientedPlanner tests completed.\n")


def test_performance():
    """Test path planning performance.
    
    测试路径规划性能。
    """
    print("Testing path planning performance...")
    
    planner = GoalOrientedPlanner()
    
    # Create test scenario
    hero_pos = {"x": 64.0, "z": 64.0}
    map_info = np.random.randint(0, 2, (21, 21), dtype=np.int8)
    chests = [
        {"pos": {"x": 70.0, "z": 70.0}, "is_collected": 0},
        {"pos": {"x": 80.0, "z": 80.0}, "is_collected": 0},
        {"pos": {"x": 90.0, "z": 90.0}, "is_collected": 0},
    ]
    buffs = [
        {"pos": {"x": 60.0, "z": 60.0}, "is_collected": 0},
    ]
    monsters = []
    
    # Measure planning time
    num_tests = 1000
    start_time = time.time()
    
    for _ in range(num_tests):
        direction = planner.plan(hero_pos, map_info, chests, buffs, monsters)
    
    end_time = time.time()
    avg_time = (end_time - start_time) / num_tests * 1000  # Convert to milliseconds
    
    print(f"Average planning time: {avg_time:.2f} ms")
    print(f"Planning rate: {1000 / avg_time:.0f} plans/second")
    
    if avg_time < 5.0:
        print("Performance: Excellent (< 5 ms)")
    elif avg_time < 10.0:
        print("Performance: Good (< 10 ms)")
    else:
        print("Performance: Needs optimization (> 10 ms)")
    
    print("Performance tests completed.\n")


def main():
    """Run all tests.
    
    运行所有测试。
    """
    print("=" * 60)
    print("Path Planning Module Tests")
    print("=" * 60 + "\n")
    
    test_local_path_planner()
    test_global_map_memory()
    test_goal_oriented_planner()
    test_performance()
    
    print("=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()