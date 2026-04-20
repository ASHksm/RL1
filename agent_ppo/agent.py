#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Agent class for Gorge Chase PPO.
峡谷追猎 PPO Agent 主类。
"""

import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

import numpy as np
import torch.nn.functional as F
from kaiwudrl.interface.agent import BaseAgent

from agent_ppo.algorithm.algorithm import Algorithm
from agent_ppo.conf.conf import Config
from agent_ppo.feature.definition import ActData, ObsData
from agent_ppo.feature.preprocessor import Preprocessor
from agent_ppo.model.model import Model
from agent_ppo.model.rnd import RNDNetwork, ForkDetector, RNDStateEncoder


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        torch.manual_seed(0)
        self.device = device
        self.model = Model(device).to(self.device)
        self.optimizer = torch.optim.Adam(
            params=self.model.parameters(),
            lr=Config.INIT_LEARNING_RATE_START,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        self.algorithm = Algorithm(self.model, self.optimizer, self.device, logger, monitor)
        self.preprocessor = Preprocessor()
        self.last_action = -1
        self.logger = logger
        self.monitor = monitor

        # RND modules / RND模块
        rnd_state_dim = 12
        self.rnd_network = RNDNetwork(rnd_state_dim, hidden_dim=64, output_dim=64).to(self.device)
        self.rnd_optimizer = torch.optim.Adam(
            params=self.rnd_network.predictor_network.parameters(),
            lr=1e-4,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        self.fork_detector = ForkDetector()
        self.rnd_state_encoder = RNDStateEncoder()
        self.rnd_enabled = True
        self.rnd_buffer = []

        # Epsilon-greedy exploration / ε-贪婪探索
        self.epsilon = 0.9  # 初始探索率
        self.epsilon_min = 0.05  # 最小探索率
        self.epsilon_decay = 0.9995  # 探索率衰减因子
        self.global_step = 0  # 全局步数计数器

        super().__init__(agent_type, device, logger, monitor)

    def reset(self, env_obs=None):
        """Reset per-episode state.

        每局开始时重置状态。
        """
        self.preprocessor.reset()
        self.last_action = -1

    def observation_process(self, env_obs):
        """Convert raw env_obs to ObsData and remain_info.

        将原始观测转换为 ObsData 和 remain_info。
        """
        feature, legal_action, reward = self.preprocessor.feature_process(env_obs, self.last_action)
        obs_data = ObsData(
            feature=list(feature),
            legal_action=legal_action,
        )
        remain_info = {"reward": reward}
        return obs_data, remain_info

    def predict(self, list_obs_data):
        """Stochastic inference for training (exploration).

        训练时随机采样动作（探索）。
        """
        feature = list_obs_data[0].feature
        legal_action = list_obs_data[0].legal_action

        logits, value, prob = self._run_model(feature, legal_action)

        # 使用ε-贪婪策略
        action = self._legal_sample(prob, use_max=False, epsilon=self.epsilon)
        d_action = self._legal_sample(prob, use_max=True)

        # 更新探索率和全局步数
        self.global_step += 1
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # 每1000步记录一次探索率
        if self.global_step % 1000 == 0 and self.logger:
            self.logger.info(f"Global step: {self.global_step}, Epsilon: {self.epsilon:.4f}")

        return [
            ActData(
                action=[action],
                d_action=[d_action],
                prob=list(prob),
                value=value,
            )
        ]

    def predict_with_rnd(self, env_obs):
        """Predict with RND-based fork exploration.

        使用RND进行岔路口探索预测。
        """
        obs_data, remain_info = self.observation_process(env_obs)
        feature = obs_data.feature
        legal_action = obs_data.legal_action

        observation = env_obs["observation"]
        frame_state = observation["frame_state"]
        map_info = observation["map_info"]
        hero_pos = frame_state["heroes"]["pos"]
        monsters = frame_state.get("monsters", [])

        monster_feats = []
        for i in range(2):
            if i < len(monsters):
                m = monsters[i]
                is_in_view = float(m.get("is_in_view", 0))
                if is_in_view:
                    m_pos = m["pos"]
                    m_x_norm = m_pos["x"] / 128.0
                    m_z_norm = m_pos["z"] / 128.0
                    raw_dist = np.sqrt((hero_pos["x"] - m_pos["x"]) ** 2 + (hero_pos["z"] - m_pos["z"]) ** 2)
                    dist_norm = min(1.0, raw_dist / (128.0 * 1.41))
                    monster_feats.append(np.array([is_in_view, m_x_norm, m_z_norm, 1.0, dist_norm], dtype=np.float32))
                else:
                    monster_feats.append(np.zeros(5, dtype=np.float32))
            else:
                monster_feats.append(np.zeros(5, dtype=np.float32))

        # Detect fork / 检测岔路口
        is_fork, valid_directions = self.fork_detector.detect_fork(hero_pos, map_info, legal_action)

        action = -1
        if self.rnd_enabled and is_fork and len(valid_directions) >= 2:
            # Encode fork state / 编码岔路口状态
            fork_state = self.rnd_state_encoder.encode_fork_state(
                hero_pos, map_info, legal_action, monster_feats, self.preprocessor.last_dist_to_obstacle
            )

            # Calculate prediction error for each direction / 计算每个方向的预测误差
            direction_scores = []
            for dir_idx in valid_directions:
                dir_state = fork_state.copy()
                dir_state[4 + dir_idx] = 1.0
                state_tensor = torch.tensor([dir_state], dtype=torch.float32).to(self.device)

                with torch.no_grad():
                    intrinsic_reward = self.rnd_network.get_intrinsic_reward(state_tensor)
                direction_scores.append((dir_idx, intrinsic_reward.cpu().item()))

            # Select direction with highest prediction error / 选择预测误差最高的方向
            direction_scores.sort(key=lambda x: x[1], reverse=True)
            action = direction_scores[0][0]

            # Store RND data for training / 存储RND数据用于训练
            self.rnd_buffer.append({
                'state': fork_state,
                'intrinsic_reward': direction_scores[0][1],
                'action': action,
            })
        else:
            # Use normal prediction with epsilon-greedy / 使用带ε-贪婪的正常预测
            logits, value, prob = self._run_model(feature, legal_action)
            action = self._legal_sample(prob, use_max=False, epsilon=self.epsilon)

        # 更新探索率和全局步数
        self.global_step += 1
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # 每1000步记录一次探索率
        if self.global_step % 1000 == 0 and self.logger:
            self.logger.info(f"Global step: {self.global_step}, Epsilon: {self.epsilon:.4f}")

        act_data = ActData(
            action=[action],
            d_action=[action],
            prob=[1.0 / 9.0] * 9,
            value=[0.0],
        )

        return act_data, remain_info

    def exploit(self, env_obs):
        """Greedy inference for evaluation.

        评估时贪心选择动作（利用）。
        """
        obs_data, _ = self.observation_process(env_obs)
        act_data = self.predict([obs_data])
        return self.action_process(act_data[0], is_stochastic=False)

    def learn(self, list_sample_data):
        """Train the model.

        训练模型。
        """
        # Train main model / 训练主模型
        main_loss = self.algorithm.learn(list_sample_data)

        # Train RND network / 训练RND网络
        rnd_loss = 0.0
        if len(self.rnd_buffer) > 0:
            rnd_loss = self._train_rnd()
            self.rnd_buffer = []

        return main_loss, rnd_loss

    def _train_rnd(self):
        """Train RND predictor network.

        训练RND预测网络。
        """
        if len(self.rnd_buffer) < 10:
            return 0.0

        states = []
        for item in self.rnd_buffer:
            states.append(item['state'])

        state_tensor = torch.tensor(np.array(states), dtype=torch.float32).to(self.device)

        target_output, pred_output = self.rnd_network(state_tensor)
        loss = F.mse_loss(pred_output, target_output.detach())

        self.rnd_optimizer.zero_grad()
        loss.backward()
        self.rnd_optimizer.step()

        return loss.item()

    def save_model(self, path=None, id="1"):
        """Save model checkpoint.

        保存模型检查点。
        """
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        state_dict_cpu = {k: v.clone().cpu() for k, v in self.model.state_dict().items()}
        torch.save(state_dict_cpu, model_file_path)
        self.logger.info(f"save model {model_file_path} successfully")

        # Save RND network / 保存RND网络
        rnd_file_path = f"{path}/rnd.ckpt-{str(id)}.pkl"
        rnd_state_dict_cpu = {k: v.clone().cpu() for k, v in self.rnd_network.state_dict().items()}
        torch.save(rnd_state_dict_cpu, rnd_file_path)
        self.logger.info(f"save RND network {rnd_file_path} successfully")

    def load_model(self, path=None, id="1"):
        """Load model checkpoint.

        加载模型检查点。
        """
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        self.model.load_state_dict(torch.load(model_file_path, map_location=self.device))
        self.logger.info(f"load model {model_file_path} successfully")

        # Load RND network / 加载RND网络
        rnd_file_path = f"{path}/rnd.ckpt-{str(id)}.pkl"
        try:
            self.rnd_network.load_state_dict(torch.load(rnd_file_path, map_location=self.device))
            self.logger.info(f"load RND network {rnd_file_path} successfully")
        except FileNotFoundError:
            self.logger.info(f"RND network file not found, using random initialization")

    def action_process(self, act_data, is_stochastic=True):
        """Unpack ActData to int action and update last_action.

        解包 ActData 为 int 动作并记录 last_action。
        """
        action = act_data.action if is_stochastic else act_data.d_action
        action_val = int(action[0])
        # 记录最后一个移动方向（非闪现动作）
        if action_val < 8:
            self.last_action = action_val
        return action_val

    def _run_model(self, feature, legal_action):
        """Run model inference, return logits, value, prob.

        执行模型推理，返回 logits、value 和动作概率。
        """
        self.model.set_eval_mode()
        obs_tensor = torch.tensor(np.array([feature]), dtype=torch.float32).to(self.device)

        with torch.no_grad():
            logits, value = self.model(obs_tensor, inference=True)

        logits_np = logits.cpu().numpy()[0]
        value_np = value.cpu().numpy()[0]

        # Legal action masked softmax / 合法动作掩码 softmax
        legal_action_np = np.array(legal_action, dtype=np.float32)
        prob = self._legal_soft_max(logits_np, legal_action_np)

        return logits_np, value_np, prob

    def _legal_soft_max(self, input_hidden, legal_action):
        """Softmax with legal action masking (numpy).

        合法动作掩码下的 softmax（numpy 版）。
        """
        _w, _e = 1e20, 1e-5
        tmp = input_hidden - _w * (1.0 - legal_action)
        tmp_max = np.max(tmp, keepdims=True)
        tmp = np.clip(tmp - tmp_max, -_w, 1)
        tmp = (np.exp(tmp) + _e) * legal_action
        return tmp / (np.sum(tmp, keepdims=True) * 1.00001)

    def _legal_sample(self, probs, use_max=False, epsilon=None):
        """Sample action from probability distribution with epsilon-greedy.

        按概率分布采样动作，支持ε-贪婪策略。
        """
        if use_max:
            return int(np.argmax(probs))
        
        # Epsilon-greedy exploration / ε-贪婪探索
        if epsilon is not None and np.random.random() < epsilon:
            # 随机选择合法动作
            legal_actions = np.where(np.array(probs) > 0)[0]
            if len(legal_actions) > 0:
                return int(np.random.choice(legal_actions))
        
        # 按概率采样
        return int(np.argmax(np.random.multinomial(1, probs, size=1)))
