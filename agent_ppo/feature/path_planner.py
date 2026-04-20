#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Path planning module for Gorge Chase PPO.
峡谷追猎 PPO 路径规划模块。
"""

import numpy as np
import heapq
from typing import List, Tuple, Optional, Dict, Set


class LocalPathPlanner:
    """Local path planner based on 21x21 field of view.
    
    基于21×21视野域的局部路径规划器。
    """
    
    def __init__(self, max_steps=50):
        self.max_steps = max_steps
        self.directions = [
            (0, -1), (0, 1), (-1, 0), (1, 0),
            (-1, -1), (-1, 1), (1, -1), (1, 1),
        ]
    
    def plan_path(self, start: Tuple[int, int], goal: Tuple[int, int], 
                 map_info: np.ndarray) -> int:
        """Plan local path using simplified A* algorithm.
        
        使用简化版A*算法规划局部路径。
        
        Args:
            start: Start position (x, z)
            goal: Goal position (x, z)
            map_info: Local map information (21x21)
        
        Returns:
            Optimal direction (0-7)
        """
        if not self._is_valid_position(start, map_info) or not self._is_valid_position(goal, map_info):
            return -1
        
        if start == goal:
            return -1
        
        # Check if goal is reachable
        if map_info[goal[1], goal[0]] != 0:
            return -1
        
        # Use BFS for simplicity (faster than A* for small maps)
        queue = [(start, [])]
        visited = set()
        visited.add(start)
        
        best_path = None
        min_cost = float('inf')
        
        while queue and len(visited) < self.max_steps:
            current, path = queue.pop(0)
            
            if current == goal:
                cost = len(path)
                if cost < min_cost:
                    min_cost = cost
                    best_path = path
                break
            
            # Explore neighbors
            for i, (dx, dz) in enumerate(self.directions):
                next_pos = (current[0] + dx, current[1] + dz)
                
                if self._is_valid_position(next_pos, map_info) and next_pos not in visited:
                    if map_info[next_pos[1], next_pos[0]] == 0:
                        visited.add(next_pos)
                        new_path = path + [i]
                        queue.append((next_pos, new_path))
        
        if best_path and len(best_path) > 0:
            return best_path[0]
        
        # No path found, return safe direction
        return self._find_safe_direction(start, map_info)
    
    def _is_valid_position(self, pos: Tuple[int, int], map_info: np.ndarray) -> bool:
        """Check if position is valid.
        
        检查位置是否有效。
        """
        x, z = pos
        return 0 <= x < map_info.shape[1] and 0 <= z < map_info.shape[0]
    
    def _find_safe_direction(self, pos: Tuple[int, int], map_info: np.ndarray) -> int:
        """Find safe direction to move.
        
        找到安全的移动方向。
        """
        x, z = pos
        best_dir = -1
        max_free_space = 0
        
        for i, (dx, dz) in enumerate(self.directions):
            next_pos = (x + dx, z + dz)
            
            if self._is_valid_position(next_pos, map_info) and map_info[next_pos[1], next_pos[0]] == 0:
                # Count free space around this position
                free_space = self._count_free_space(next_pos, map_info)
                if free_space > max_free_space:
                    max_free_space = free_space
                    best_dir = i
        
        return best_dir
    
    def _count_free_space(self, pos: Tuple[int, int], map_info: np.ndarray, radius: int = 2) -> int:
        """Count free space around position.
        
        计算位置周围的空间大小。
        """
        x, z = pos
        count = 0
        
        for dz in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                check_pos = (x + dx, z + dz)
                if self._is_valid_position(check_pos, map_info) and map_info[check_pos[1], check_pos[0]] == 0:
                    count += 1
        
        return count


class GlobalMapMemory:
    """Global map memory for 128x128 map.
    
    128×128全局地图记忆系统。
    """
    
    def __init__(self, map_size=128):
        self.map_size = map_size
        self.global_map = np.zeros((map_size, map_size), dtype=np.int8)
        self.visited_positions = set()
        self.chest_positions = set()
        self.buff_positions = set()
    
    def update_map(self, hero_pos: Dict, map_info: np.ndarray, 
                  chests: List[Dict], buffs: List[Dict]):
        """Update global map with local observation.
        
        使用局部观测更新全局地图。
        """
        hero_x, hero_z = int(hero_pos["x"]), int(hero_pos["z"])
        
        # Update local map information
        center = len(map_info) // 2
        for dz in range(-center, center + 1):
            for dx in range(-center, center + 1):
                global_x = hero_x + dx
                global_z = hero_z + dz
                
                if 0 <= global_x < self.map_size and 0 <= global_z < self.map_size:
                    local_x, local_z = center + dx, center + dz
                    if 0 <= local_x < len(map_info[0]) and 0 <= local_z < len(map_info):
                        self.global_map[global_z, global_x] = map_info[local_z, local_x]
        
        # Update visited positions
        self.visited_positions.add((hero_x, hero_z))
        
        # Update chest positions
        for chest in chests:
            if chest.get("is_collected", 0) == 0:
                chest_pos = chest["pos"]
                self.chest_positions.add((int(chest_pos["x"]), int(chest_pos["z"])))
        
        # Update buff positions
        for buff in buffs:
            if buff.get("is_collected", 0) == 0:
                buff_pos = buff["pos"]
                self.buff_positions.add((int(buff_pos["x"]), int(buff_pos["z"])))
    
    def get_local_map(self, hero_pos: Dict, radius: int = 10) -> np.ndarray:
        """Get local map around hero position.
        
        获取英雄周围的局部地图。
        """
        hero_x, hero_z = int(hero_pos["x"]), int(hero_pos["z"])
        
        local_size = 2 * radius + 1
        local_map = np.zeros((local_size, local_size), dtype=np.int8)
        
        for dz in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                global_x = hero_x + dx
                global_z = hero_z + dz
                
                if 0 <= global_x < self.map_size and 0 <= global_z < self.map_size:
                    local_map[radius + dz, radius + dx] = self.global_map[global_z, global_x]
        
        return local_map
    
    def get_nearest_goal(self, hero_pos: Dict, goal_type: str = "chest") -> Optional[Tuple[int, int]]:
        """Get nearest goal position.
        
        获取最近的目标位置。
        """
        hero_x, hero_z = int(hero_pos["x"]), int(hero_pos["z"])
        
        if goal_type == "chest":
            goals = self.chest_positions
        elif goal_type == "buff":
            goals = self.buff_positions
        else:
            return None
        
        if not goals:
            return None
        
        nearest_goal = None
        min_dist = float('inf')
        
        for goal_x, goal_z in goals:
            dist = np.sqrt((hero_x - goal_x) ** 2 + (hero_z - goal_z) ** 2)
            if dist < min_dist:
                min_dist = dist
                nearest_goal = (goal_x, goal_z)
        
        return nearest_goal
    
    def remove_goal(self, pos: Tuple[int, int]):
        """Remove goal from memory.
        
        从记忆中移除目标。
        """
        if pos in self.chest_positions:
            self.chest_positions.remove(pos)
        if pos in self.buff_positions:
            self.buff_positions.remove(pos)


class GoalOrientedPlanner:
    """Goal-oriented path planner.
    
    目标导向路径规划器。
    """
    
    def __init__(self):
        self.local_planner = LocalPathPlanner()
        self.global_map = GlobalMapMemory()
    
    def plan(self, hero_pos: Dict, map_info: np.ndarray, 
             chests: List[Dict], buffs: List[Dict],
             monsters: List[Dict]) -> int:
        """Plan action based on goals.
        
        基于目标规划动作。
        """
        # Update global map
        self.global_map.update_map(hero_pos, map_info, chests, buffs)
        
        # Get hero position
        hero_x, hero_z = int(hero_pos["x"]), int(hero_pos["z"])
        start = (hero_x, hero_z)
        
        # Priority: Chest > Buff > Safe area
        goal = self.global_map.get_nearest_goal(hero_pos, "chest")
        if goal is None:
            goal = self.global_map.get_nearest_goal(hero_pos, "buff")
        
        if goal is not None:
            # Check if goal is in local view
            center = len(map_info) // 2
            goal_local_x = goal[0] - hero_x + center
            goal_local_z = goal[1] - hero_z + center
            
            if 0 <= goal_local_x < len(map_info[0]) and 0 <= goal_local_z < len(map_info):
                goal_local = (goal_local_x, goal_local_z)
                
                # Plan path to goal
                direction = self.local_planner.plan_path(start, goal_local, map_info)
                
                if direction >= 0:
                    return direction
        
        # No reachable goal, find safe direction
        return self.local_planner._find_safe_direction(start, map_info)
    
    def reset(self):
        """Reset planner state.
        
        重置规划器状态。
        """
        self.global_map = GlobalMapMemory()