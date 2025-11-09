'''
EVCity / EV2Gym 环境：
- 基于 Gymnasium 的城市级充放电仿真环境（可对接 RL / Baselines）。
- 也支持“脱离 Gym”的独立仿真（回放、MPC、Gurobi 优化等）。
'''

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import datetime
import pickle
import os
import random
from copy import deepcopy
import yaml
import json

# 回放对象（保存/加载仿真轨迹与统计）
from ev2gym.models.replay import EvCityReplay
# 绘图与单步可视化
from ev2gym.visuals.plots import ev_city_plot, visualize_step
# 通用工具函数：统计、打印、功率潜力、统计变量初始化
from ev2gym.utilities.utils import (get_statistics, print_statistics,
                                    calculate_charge_power_potential,
                                    init_statistic_variables)
# 各类数据加载器：EV 出现场景、目标功率、变压器、充电桩、EV 参数、电价、配电网
from ev2gym.utilities.loaders import (load_ev_spawn_scenarios,
                                      load_power_setpoints,
                                      load_transformers,
                                      load_ev_charger_profiles,
                                      load_ev_profiles,
                                      load_electricity_prices,
                                      load_grid)
# 实时渲染器（可选）
from ev2gym.visuals.render import Renderer

# 默认奖励函数与状态函数
from ev2gym.rl_agent.reward import SquaredTrackingErrorReward
from ev2gym.rl_agent.state import PublicPST


class EV2Gym(gym.Env):
    """
    核心环境类：
    - 观测由 state_function 生成（默认 PublicPST）
    - 奖励由 reward_function 计算（默认 跟踪误差平方为负）
    - 可选 cost_function（用于代价/约束统计，非 Gym 必需）
    """

    def __init__(self,
                 config_file=None,               # YAML 配置文件路径（必需）
                 load_from_replay_path=None,     # 可选：从回放还原同一场景
                 replay_save_path='./replay/',   # 回放保存目录
                 generate_rnd_game=True,         # （保留项）是否生成无终止条件的随机游戏
                 seed=None,                      # 随机种子（若 None 则随机生成）
                 save_replay=False,              # 是否保存回放
                 save_plots=False,               # 是否保存绘图结果
                 state_function=PublicPST,       # 状态函数（返回观测向量）
                 reward_function=SquaredTrackingErrorReward,  # 奖励函数
                 cost_function=None,             # 代价函数（可选）
                 eval_mode="Normal",             # 评估模式：Normal / Unstirred / Optimal（影响回放统计）
                 lightweight_plots=False,        # 轻量绘图模式（大规模仿真时减少开销）
                 empty_ports_at_end_of_simulation=True,  # 结束时是否清空端口
                 extra_sim_name=None,            # 额外的仿真名称前缀
                 verbose=False,                  # 打印仿真日志
                 render_mode=None,               # 实时渲染模式开关
                 ):
        super(EV2Gym, self).__init__()

        if verbose:
            print(f'Initializing EV2Gym environment...')

        # 1) 读取 YAML 配置（必须提供）
        assert config_file is not None, "Please provide a config file!!!"
        self.config = yaml.load(open(config_file, 'r', encoding='utf-8'), Loader=yaml.FullLoader)

        # 2) 保存构造参数与通用开关
        self.generate_rnd_game = generate_rnd_game
        self.load_from_replay_path = load_from_replay_path
        self.empty_ports_at_end_of_simulation = empty_ports_at_end_of_simulation
        self.save_replay = save_replay
        self.save_plots = save_plots
        self.lightweight_plots = lightweight_plots
        self.eval_mode = eval_mode
        self.verbose = verbose
        self.render_mode = render_mode                           # 是否实时渲染
        self.simulation_length = self.config['simulation_length']# 仿真总步数
        self.replay_path = replay_save_path                      # 回放目录

        cs = self.config['number_of_charging_stations']          # 充电站数量（来自配置）

        # 注入可替换的“状态/奖励/代价”函数（策略外化，便于实验切换）
        self.reward_function = reward_function
        self.state_function = state_function
        self.cost_function = cost_function

        # 3) 随机种子统一管理
        if seed is None:
            self.seed = np.random.randint(0, 1000000)
        else:
            self.seed = seed
        np.random.seed(self.seed)
        random.seed(self.seed)

        # 额外的“变体种子”（tr_seed）可覆盖（-1 表示与主 seed 同步）
        self.tr_seed = self.config['tr_seed']
        if self.tr_seed == -1:
            self.tr_seed = self.seed
        self.tr_rng = np.random.default_rng(seed=self.tr_seed)

        # 4) 两种初始化路径：
        #    a) 从回放还原场景
        #    b) 按 YAML 配置构建新场景
        if load_from_replay_path is not None:
            # a) 从回放文件加载固定场景（保证可复现对比）
            with open(load_from_replay_path, 'rb') as file:
                self.replay = pickle.load(file)

            sim_name = self.replay.replay_path.split('replay_')[-1].split('.')[0]
            self.sim_name = sim_name + '_replay'
            self.sim_date = self.replay.sim_date
            self.timescale = self.replay.timescale
            self.cs = self.replay.n_cs
            self.number_of_transformers = self.replay.n_transformers
            self.number_of_ports_per_cs = self.replay.max_n_ports
            self.scenario = self.replay.scenario
            self.heterogeneous_specs = self.replay.heterogeneous_specs
            self.simulate_grid = self.replay.simulate_grid

        else:
            # b) 读取 YAML 配置并随机化起始时间（可选）
            assert cs is not None, "Please provide the number of charging stations"
            self.cs = cs

            self.number_of_ports_per_cs = self.config['number_of_ports_per_cs']
            self.number_of_transformers = self.config['number_of_transformers']
            self.timescale = self.config['timescale']            # 步长（分钟）
            self.scenario = self.config['scenario']              # 场景类型（如 workplace）
            self.simulation_length = int(self.config['simulation_length'])
            self.simulate_grid = self.config['simulate_grid']    # 是否启用配电网仿真

            # 随机起始时间（可选工作日/周末筛选）
            if self.config['random_day']:
                if "random_hour" in self.config and self.config["random_hour"]:
                    self.config['hour'] = random.randint(5, 15)

                self.sim_date = datetime.datetime(
                    2022, 1, 1, self.config['hour'], self.config['minute']
                ) + datetime.timedelta(days=random.randint(0, int(1.5*365)))

                if self.scenario == 'workplace':
                    while self.sim_date.weekday() > 4:  # 跳过周末
                        self.sim_date += datetime.timedelta(days=1)

                if self.config['simulation_days'] == "weekdays":
                    while self.sim_date.weekday() > 4:
                        self.sim_date += datetime.timedelta(days=1)
                elif self.config['simulation_days'] == "weekends" and self.scenario != 'workplace':
                    while self.sim_date.weekday() < 5:
                        self.sim_date += datetime.timedelta(days=1)
            else:
                # 固定日期
                self.sim_date = datetime.datetime(self.config['year'],
                                                  self.config['month'],
                                                  self.config['day'],
                                                  self.config['hour'],
                                                  self.config['minute'])
            self.replay = None
            # 仿真名称：时间戳
            self.sim_name = f'sim_{datetime.datetime.now().strftime("%Y_%m_%d_%f")}'
            self.heterogeneous_specs = self.config['heterogeneous_ev_specs']

        self.stats = None

        # 大规模场景自动启用轻量绘图
        if self.cs > 100:
            self.lightweight_plots = True

        self.sim_starting_date = self.sim_date

        # 5) 读取充电网络拓扑（可选的 JSON）
        try:
            with open(self.config['charging_network_topology']) as json_file:
                self.charging_network_topology = json.load(json_file)
        except FileNotFoundError:
            if not self.config['charging_network_topology'] == 'None':
                print(f'Did not find file {self.config["charging_network_topology"]}')
            self.charging_network_topology = None

        # 追加自定义仿真名前缀（可选）
        self.sim_name = (extra_sim_name + self.sim_name) if extra_sim_name is not None else self.sim_name

        # 6) 载入各类模型/数据
        self.grid = load_grid(self)                         # 配电网
        self.transformers = load_transformers(self)         # 变压器实例
        self.charging_stations = load_ev_charger_profiles(self)  # 充电站与端口

        # 计算全局“动作维度”= 所有充电站端口数之和
        self.number_of_ports = np.array([cs.n_ports for cs in self.charging_stations]).sum()

        # 载入 EV 到达/离开场景（若不是从回放加载）
        if self.load_from_replay_path is None:
            load_ev_spawn_scenarios(self)

        self.price_data = None
        self.reset(seed=seed)   # 完成一次 reset 以初始化状态与缓存
        self.done = False

        # 7) 结果目录准备
        if self.save_replay:
            os.makedirs(self.replay_path, exist_ok=True)

        if self.render_mode:
            self.renderer = Renderer(self)  # 实时渲染器

        if self.save_plots:
            os.makedirs("./results", exist_ok=True)
            print(f"Creating directory: ./results/{self.sim_name}")
            os.makedirs(f"./results/{self.sim_name}", exist_ok=True)

        # 8) 定义动作空间：长度=端口总数；值域 [-1,1]（若禁止放电则 [0,1]）
        high = np.ones([self.number_of_ports])
        if self.config['v2g_enabled']:
            lows = -1 * np.ones([self.number_of_ports])
        else:
            lows = np.zeros([self.number_of_ports])
        self.action_space = spaces.Box(low=lows, high=high, dtype=np.float64)

        # 9) 定义观测空间：由 state_function 返回向量，使用其长度设定 Box 维度
        obs_dim = len(self._get_observation())
        high = np.inf * np.ones([obs_dim])
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float64)

        # 10) 观测掩码：标记哪些端口当前有车连接（用于动作可行性/可视化）
        self.observation_mask = np.zeros(self.number_of_ports)

    def reset(self, seed=None, options=None, **kwargs):
        '''重置环境到初始状态，返回 (state, info)'''
        # 重置随机性
        if seed is None:
            self.seed = np.random.randint(0, 1000000)
        else:
            self.seed = seed
        np.random.seed(self.seed)
        random.seed(self.seed)
        if self.tr_seed == -1:
            self.tr_seed = self.seed
        self.tr_rng = np.random.default_rng(seed=self.tr_seed)

        self.current_step = 0
        self.stats = None

        # 充电站与变压器复位
        for cs in self.charging_stations:
            cs.reset()
        for tr in self.transformers:
            tr.reset(step=self.current_step)

        # 重置仿真起始日期（从回放或随机/固定日期）
        if self.load_from_replay_path is not None or not self.config['random_day']:
            self.sim_date = self.sim_starting_date
        else:
            # 重新采样日期（与 __init__ 中逻辑一致）
            if "random_hour" in self.config and self.config["random_hour"]:
                self.config['hour'] = random.randint(5, 15)
            self.sim_date = datetime.datetime(
                2022, 1, 1, self.config['hour'], self.config['minute']
            ) + datetime.timedelta(days=random.randint(0, int(1.5*365)))

            if self.scenario == 'workplace':
                while self.sim_date.weekday() > 4:
                    self.sim_date += datetime.timedelta(days=1)

            if self.config['simulation_days'] == "weekdays":
                while self.sim_date.weekday() > 4:
                    self.sim_date += datetime.timedelta(days=1)
            elif self.config['simulation_days'] == "weekends" and self.scenario != 'workplace':
                while self.sim_date.weekday() < 5:
                    self.sim_date += datetime.timedelta(days=1)

        self.sim_starting_date = self.sim_date

        # 加载 EV 参数、电价、目标功率
        self.EVs_profiles = load_ev_profiles(self)
        self.charge_prices, self.discharge_prices = load_electricity_prices(self)
        self.power_setpoints = load_power_setpoints(self)

        # 运行时变量与统计初始化
        self.EVs = []
        init_statistic_variables(self)

        # 配电网仿真：初始化母线有功/无功与电压
        if self.simulate_grid:
            if self.load_from_replay_path is not None:
                load_data = self.replay.load_data
                pv_data = self.replay.pv_data
            else:
                load_data = None
                pv_data = None

            active_power, reactive_power = self.grid.reset(
                self.sim_date, load_data=load_data, pv_data=pv_data)

            self.node_active_power[1:, self.current_step] = active_power
            self.node_reactive_power[1:, self.current_step] = reactive_power
        else:
            # 若不模拟电网，填零矩阵（维度与 34 节点示例对齐）
            self.node_active_power = np.zeros((34, self.simulation_length))
            self.node_reactive_power = np.zeros((34, self.simulation_length))

        state = self._get_observation()
        return state, {}

    def step(self, actions, visualize=False):
        '''
        执行一步仿真：
        输入:
            actions: 长度=端口总数的向量，取值范围 [-1,1]（按配置可能是 [0,1]）
        返回:
            observation, reward, done, truncated, info
        '''
        assert not self.done, "Episode is done, please reset the environment"

        if self.verbose:
            print("-"*80)

        # 累计量与临时记录
        total_costs = 0
        total_invalid_action_punishment = 0
        user_satisfaction_list = []
        self.departing_evs = []           # 本步离开的 EV 列表

        self.current_ev_departed = 0
        self.current_ev_arrived = 0
        port_counter = 0

        # 每步开始：变压器清零“本步量”
        for tr in self.transformers:
            tr.reset(step=self.current_step)

        # 1) 遍历充电站，切片分发动作并推进每个站点
        for i, cs in enumerate(self.charging_stations):
            n_ports = cs.n_ports
            # 对应站点的动作切片 + 当前电价（充/放）
            costs, user_satisfaction, invalid_action_punishment, ev = cs.step(
                actions[port_counter:port_counter + n_ports],
                self.charge_prices[cs.id, self.current_step],
                self.discharge_prices[cs.id, self.current_step])

            self.departing_evs += ev                 # 收集离站 EV
            user_satisfaction_list += list(user_satisfaction)

            # 聚合功率（站点级→系统级）
            self.current_power_usage[self.current_step] += cs.current_power_output

            # 2) 将站点电流/功率回写到相连变压器（用于过载/潮流）
            self.transformers[cs.connected_transformer].step(
                cs.current_total_amps, cs.current_power_output)

            # 费用/违规惩罚累计
            total_costs += costs
            total_invalid_action_punishment += invalid_action_punishment
            self.current_ev_departed += len(user_satisfaction)

            port_counter += n_ports

        # 3) 若模拟电网：写入 EV 注入到节点，再做一次潮流求解
        if self.simulate_grid:
            for tr in self.transformers:
                self.node_ev_power[tr.id + 1:, self.current_step] = tr.current_power

            active_power, reactive_power, vm = self.grid.step(
                self.node_ev_power[1:, self.current_step])

            self.node_active_power[1:, self.current_step] = active_power
            self.node_reactive_power[1:, self.current_step] = reactive_power
            self.node_voltage[:, self.current_step] = vm

        # 4) 生成新到达的 EV（根据预生成的到达表）
        counter = self.total_evs_spawned
        for i, ev in enumerate(self.EVs_profiles[counter:]):
            if ev.time_of_arrival == self.current_step + 1:
                ev = deepcopy(ev)
                ev.reset()
                ev.simulation_length = self.simulation_length
                index = self.charging_stations[ev.location].spawn_ev(ev)

                if not self.lightweight_plots:
                    # 记录到达/离开时间用于可视化
                    self.port_arrival[f'{ev.location}.{index}'].append(
                        (self.current_step+1, ev.time_of_departure+1))

                self.total_evs_spawned += 1
                self.current_ev_arrived += 1
                self.EVs.append(ev)

            elif ev.time_of_arrival > self.current_step + 1:
                break

        # 5) 更新统计量（变压器过载、站点功率、端口信号/SOC 等）
        self._update_power_statistics(self.departing_evs)

        # 6) 时间推进与功率潜力（下一步的理论上限）
        self.current_step += 1
        self._step_date()
        if self.current_step < self.simulation_length:
            self.charge_power_potential[self.current_step] = calculate_charge_power_potential(self)

        # 7) 停车场在站 EV 计数
        self.current_evs_parked += self.current_ev_arrived - self.current_ev_departed

        # 8) 计算奖励/代价
        reward = self._calculate_reward(total_costs,
                                        user_satisfaction_list,
                                        total_invalid_action_punishment)

        if self.cost_function is not None:
            cost = self.cost_function(self,
                                      total_costs,
                                      user_satisfaction_list,
                                      total_invalid_action_punishment)
        else:
            cost = None

        # 9) 可选单步可视化 + 渲染
        if visualize:
            visualize_step(self)
        self.render()

        # 10) 终止/截断判断与返回
        return self._check_termination(reward, cost)

    def _check_termination(self, reward, cost):
        '''检查是否结束，或输出中间统计信息'''
        truncated = False

        # 动作掩码：1 表示该端口有 EV 连接（用于算法可见性/统计）
        action_mask = np.zeros(self.number_of_ports)
        for i, cs in enumerate(self.charging_stations):
            for j in range(cs.n_ports):
                if cs.evs_connected[j] is not None:
                    action_mask[i*cs.n_ports + j] = 1

        # 到达仿真末尾：整理统计、保存回放与图
        if self.current_step >= self.simulation_length:
            self.done = True
            self.stats = get_statistics(self)
            self.stats['action_mask'] = action_mask
            self.cost = cost

            if self.verbose:
                print_statistics(self)
                print(f"Episode finished after {self.current_step} timesteps\n")

            if self.save_replay:
                self._save_sim_replay()

            if self.save_plots:
                # 保存环境快照（便于复盘）
                with open(f"./results/{self.sim_name}/env.pkl", 'wb') as f:
                    self.renderer = None
                    pickle.dump(self, f)
                ev_city_plot(self)

            # Gymnasium: 返回 (obs, reward, terminated, truncated, info)
            return self._get_observation(), reward, True, truncated, self.stats

        else:
            # 中间步返回的 info
            stats = {
                'cost': cost,
                'action_mask': action_mask,
            }
            return self._get_observation(), reward, False, truncated, stats

    def render(self):
        '''实时渲染（若开启）'''
        if self.render_mode:
            self.renderer.render()

    def _save_sim_replay(self):
        '''保存回放（关键统计与轨迹），返回路径'''
        replay = EvCityReplay(self)
        print(f"Saving replay file at {replay.replay_path}")
        with open(replay.replay_path, 'wb') as f:
            pickle.dump(replay, f)
        return replay.replay_path

    def set_save_plots(self, save_plots):
        '''运行时切换是否保存绘图与目录准备'''
        if save_plots:
            os.makedirs("./results", exist_ok=True)
            print(f"Creating directory: ./results/{self.sim_name}")
            os.makedirs(f"./results/{self.sim_name}", exist_ok=True)
        self.save_plots = save_plots

    def _update_power_statistics(self, departing_evs):
        '''更新本步的功率/电流/电压等统计量（用于可视化与评估）'''
        # 变压器侧统计（过载、不可调负荷、光伏）
        for tr in self.transformers:
            self.tr_overload[tr.id, self.current_step] = tr.get_how_overloaded()
            self.tr_inflexible_loads[tr.id, self.current_step] = tr.inflexible_load[self.current_step]
            self.tr_solar_power[tr.id, self.current_step] = tr.solar_power[self.current_step]

        # 充电站与端口侧统计
        for cs in self.charging_stations:
            self.cs_power[cs.id, self.current_step] = cs.current_power_output
            self.cs_current[cs.id, self.current_step] = cs.current_total_amps

            for port in range(cs.n_ports):
                if not self.lightweight_plots:
                    self.port_current_signal[port, cs.id, self.current_step] = cs.current_signal[port]
                ev = cs.evs_connected[port]
                if ev is not None and not self.lightweight_plots:
                    self.port_current[port, cs.id, self.current_step] = ev.actual_current
                    self.port_energy_level[port, cs.id, self.current_step] = ev.current_capacity/ev.battery_capacity

            # 对于刚离开的 EV，把最后时刻的数据补到曲线上
            for ev in self.departing_evs:
                if not self.lightweight_plots:
                    self.port_energy_level[ev.id, ev.location, self.current_step] = ev.current_capacity/ev.battery_capacity
                    self.port_current[ev.id, ev.location, self.current_step] = ev.actual_current

    def _step_date(self):
        '''时间推进一个步长（分钟由 timescale 决定）'''
        self.sim_date = self.sim_date + datetime.timedelta(minutes=self.timescale)

    def _get_observation(self):
        '''调用外部 state_function 生成观测向量'''
        return self.state_function(self)

    def set_cost_function(self, cost_function):
        '''设置代价函数（运行时可切换）'''
        self.cost_function = cost_function

    def set_reward_function(self, reward_function):
        '''设置奖励函数（运行时可切换）'''
        self.reward_function = reward_function

    def _calculate_reward(self, total_costs, user_satisfaction_list, invalid_action_punishment):
        '''计算本步奖励并累计到 total_reward'''
        reward = self.reward_function(self, total_costs, user_satisfaction_list, invalid_action_punishment)
        self.total_reward += reward
        return reward
