#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Feature preprocessor and reward design for Gorge Chase PPO.
峡谷追猎 PPO 特征预处理与奖励设计。
"""

import numpy as np

# Map size / 地图尺寸（128×128）
MAP_SIZE = 128.0
# Max monster speed / 最大怪物速度
MAX_MONSTER_SPEED = 5.0
# Max distance bucket / 距离桶最大值
MAX_DIST_BUCKET = 5.0
# Max flash cooldown / 最大闪现冷却步数
MAX_FLASH_CD = 2000.0
# Max buff duration / buff最大持续时间
MAX_BUFF_DURATION = 50.0


def _norm(v, v_max, v_min=0.0):
    """Normalize value to [0, 1].

    将值归一化到 [0, 1]。
    """
    v = float(np.clip(v, v_min, v_max))
    return (v - v_min) / (v_max - v_min) if (v_max - v_min) > 1e-6 else 0.0


def _dist_point_to_segment(px, pz, x1, z1, x2, z2):
    """Calculate distance from point to line segment.

    计算点到线段的距离。
    """
    dx = x2 - x1
    dz = z2 - z1
    if dx == 0 and dz == 0:
        return np.sqrt((px - x1) ** 2 + (pz - z1) ** 2)
    t = ((px - x1) * dx + (pz - z1) * dz) / (dx * dx + dz * dz)
    t = max(0, min(1, t))
    proj_x = x1 + t * dx
    proj_z = z1 + t * dz
    return np.sqrt((px - proj_x) ** 2 + (pz - proj_z) ** 2)


class Preprocessor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step_no = 0
        self.max_step = 200
        self.last_min_monster_dist_norm = 0.5
        self.collected_chests = 0
        self.last_hero_pos = None
        self.last_flash_pos = None
        self.last_dist_to_nearest_monster = 1.0
        self.last_buff_remaining = 0.0

    def feature_process(self, env_obs, last_action):
        """Process env_obs into feature vector, legal_action mask, and reward.

        将 env_obs 转换为特征向量、合法动作掩码和即时奖励。
        """
        observation = env_obs["observation"]
        frame_state = observation["frame_state"]
        env_info = observation["env_info"]
        map_info = observation["map_info"]
        legal_act_raw = observation["legal_action"]

        self.step_no = observation["step_no"]
        self.max_step = env_info.get("max_step", 200)

        # Hero self features (4D) / 英雄自身特征
        hero = frame_state["heroes"]
        hero_pos = hero["pos"]
        hero_x_norm = _norm(hero_pos["x"], MAP_SIZE)
        hero_z_norm = _norm(hero_pos["z"], MAP_SIZE)
        flash_cd_norm = _norm(hero["flash_cooldown"], MAX_FLASH_CD)
        buff_remain_norm = _norm(hero["buff_remaining_time"], MAX_BUFF_DURATION)

        hero_feat = np.array([hero_x_norm, hero_z_norm, flash_cd_norm, buff_remain_norm], dtype=np.float32)

        # Monster features (5D x 2) / 怪物特征
        monsters = frame_state.get("monsters", [])
        monster_feats = []
        for i in range(2):
            if i < len(monsters):
                m = monsters[i]
                is_in_view = float(m.get("is_in_view", 0))
                m_pos = m["pos"]
                if is_in_view:
                    m_x_norm = _norm(m_pos["x"], MAP_SIZE)
                    m_z_norm = _norm(m_pos["z"], MAP_SIZE)
                    m_speed_norm = _norm(m.get("speed", 1), MAX_MONSTER_SPEED)

                    # Euclidean distance / 欧式距离
                    raw_dist = np.sqrt((hero_pos["x"] - m_pos["x"]) ** 2 + (hero_pos["z"] - m_pos["z"]) ** 2)
                    dist_norm = _norm(raw_dist, MAP_SIZE * 1.41)
                else:
                    m_x_norm = 0.0
                    m_z_norm = 0.0
                    m_speed_norm = 0.0
                    dist_norm = 1.0
                monster_feats.append(
                    np.array([is_in_view, m_x_norm, m_z_norm, m_speed_norm, dist_norm], dtype=np.float32)
                )
            else:
                monster_feats.append(np.zeros(5, dtype=np.float32))

        # Local map features (441D) / 局部地图特征
        map_feat = np.zeros(441, dtype=np.float32)
        if map_info is not None and len(map_info) >= 21:
            center = len(map_info) // 2
            flat_idx = 0
            for row in range(center - 10, center + 11):
                for col in range(center - 10, center + 11):
                    if 0 <= row < len(map_info) and 0 <= col < len(map_info[0]):
                        map_feat[flat_idx] = float(map_info[row][col] != 0)
                    flat_idx += 1

        # Legal action mask (9D) / 合法动作掩码
        legal_action = [1] * 9
        if isinstance(legal_act_raw, list) and legal_act_raw:
            if isinstance(legal_act_raw[0], bool):
                for j in range(min(8, len(legal_act_raw))):
                    legal_action[j] = int(legal_act_raw[j])
            else:
                valid_set = {int(a) for a in legal_act_raw if int(a) < 8}
                legal_action = [1 if j in valid_set else 0 for j in range(8)]

        # 检查闪现动作的合法性
        if hero["flash_cooldown"] > 0:
            legal_action[8] = 0
        else:
            legal_action[8] = 1

        if sum(legal_action) == 0:
            legal_action = [1] * 9

        # Progress features (2D) / 进度特征
        step_norm = _norm(self.step_no, self.max_step)
        survival_ratio = step_norm
        progress_feat = np.array([step_norm, survival_ratio], dtype=np.float32)

        # Concatenate features / 拼接特征
        feature = np.concatenate(
            [
                hero_feat,
                monster_feats[0],
                monster_feats[1],
                map_feat,
                np.array(legal_action, dtype=np.float32),
                progress_feat,
            ]
        )

        # Step reward / 即时奖励
        cur_min_dist_norm = 1.0
        for m_feat in monster_feats:
            if m_feat[0] > 0:
                cur_min_dist_norm = min(cur_min_dist_norm, m_feat[4])

        survive_reward = 0.01
        dist_shaping = 0.1 * (cur_min_dist_norm - self.last_min_monster_dist_norm)

        # Chest reward / 宝箱奖励
        current_chests = env_info.get("chest_collected", 0)
        new_chests = max(0, current_chests - self.collected_chests)
        chest_reward = 0.0
        if new_chests > 0:
            base_reward = 0.5  # 基础奖励/个
            incremental_reward = 0.1  # 递增系数
            chest_reward = base_reward * new_chests
            # 递增奖励（累加）
            for i in range(1, new_chests + 1):
                chest_reward += incremental_reward * (self.collected_chests - i + 1)
        self.collected_chests = current_chests

        # Flash reward / 闪现奖励
        flash_reward = 0.0
        if last_action == 8:  # 如果上一个动作是闪现
            # 基础闪现奖励
            flash_reward = 0.3

            # 计算闪现前后与最近怪物的距离
            hero_x, hero_z = hero_pos["x"], hero_pos["z"]
            last_hero_x, last_hero_z = self.last_hero_pos["x"], self.last_hero_pos["z"] if self.last_hero_pos else (hero_x, hero_z)

            # 计算欧几里得距离
            def calc_dist(x1, z1, x2, z2):
                return np.sqrt((x1 - x2) ** 2 + (z1 - z2) ** 2)

            # 获取最近怪物的位置和距离
            min_dist_before = self.last_dist_to_nearest_monster
            min_dist_after = 1.0
            nearest_monster_pos = None
            for m in monsters:
                if m.get("is_in_view", 0):
                    m_pos = m["pos"]
                    d = calc_dist(hero_x, hero_z, m_pos["x"], m_pos["z"])
                    if d < min_dist_after:
                        min_dist_after = d
                        nearest_monster_pos = m_pos

            # 检测闪现是否穿越墙体
            crossed_wall = False
            if map_info and len(map_info) > 0:
                steps = 20
                dx = (hero_x - last_hero_x) / steps
                dz = (hero_z - last_hero_z) / steps
                for step_i in range(1, steps):
                    check_x = last_hero_x + dx * step_i
                    check_z = last_hero_z + dz * step_i
                    grid_x = int(check_x)
                    grid_z = int(check_z)
                    if 0 <= grid_x < len(map_info[0]) and 0 <= grid_z < len(map_info):
                        if map_info[grid_z][grid_x] != 0:
                            crossed_wall = True
                            break

            # 检测闪现是否穿越怪物
            crossed_monster = False
            if nearest_monster_pos:
                dist_line_to_monster = _dist_point_to_segment(
                    nearest_monster_pos["x"], nearest_monster_pos["z"],
                    last_hero_x, last_hero_z,
                    hero_x, hero_z
                )
                if dist_line_to_monster < 1.0:  # 假设怪物半径为1
                    crossed_monster = True

            # 计算奖励
            if crossed_wall:
                # 穿越墙体：使用策略奖励而非距离奖励
                flash_reward += 1.0  # 高额奖励，因为闪现穿越墙体是高级操作
            elif crossed_monster:
                # 穿越怪物：最高奖励，特别是用于逃离死角
                flash_reward += 2.0  # 穿越怪物是逃生关键技能
            elif min_dist_after < min_dist_before:
                # 没有穿越障碍物，但成功远离怪物：按距离比例奖励
                dist_improvement = min_dist_after - min_dist_before
                flash_reward += abs(dist_improvement) * 3.0  # 按改善距离的比例奖励
            else:
                # 原地闪现或没效果：惩罚无效操作
                flash_reward -= 0.5  # 负奖励，惩罚浪费闪现的行为

            # 更新闪现位置记录
            self.last_flash_pos = {"x": hero_x, "z": hero_z}
            self.last_dist_to_nearest_monster = min_dist_after
        else:
            # 非闪现动作，更新位置记录
            self.last_hero_pos = {"x": hero_pos["x"], "z": hero_pos["z"]}
            # 更新最近怪物距离
            self.last_dist_to_nearest_monster = cur_min_dist_norm

        self.last_min_monster_dist_norm = cur_min_dist_norm

        # Speed buff reward / 加速增益奖励
        buff_reward = 0.0
        current_buff = hero["buff_remaining_time"]
        # 检测是否拾取了新的buff
        newly_picked_buff = current_buff > self.last_buff_remaining and self.last_buff_remaining == 0.0 and current_buff > 0
        # 检测是否在buff持续期间且成功远离怪物
        using_buff_effectively = current_buff > 0 and last_action < 8 and cur_min_dist_norm > self.last_min_monster_dist_norm

        if newly_picked_buff:
            # 拾取新buff的奖励
            buff_reward = 0.5
        elif using_buff_effectively:
            # 在buff期间有效利用：给予额外奖励
            buff_reward = 0.2

        # 更新buff状态
        self.last_buff_remaining = current_buff

        reward = [survive_reward + dist_shaping + chest_reward + flash_reward + buff_reward]

        return feature, legal_action, reward
