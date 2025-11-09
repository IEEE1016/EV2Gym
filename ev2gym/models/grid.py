'''
本文件改编自 https://github.com/ShengrenHou/RL-ADN 的实现。

引用（请按需在论文/项目中引用）：
Shengren Hou, Shuyi Gao, Weijie Xia, Edgar Mauricio Salazar Duque, Peter Palensky, Pedro P. Vergara,
RL-ADN: A high-performance Deep Reinforcement Learning environment for optimal Energy Storage Systems dispatch in active distribution networks, Energy and AI,
Volume 19, 2025, 100457, ISSN 2666-5468, https://doi.org/10.1016/j.egyai.2024.100457
'''

import numpy as np
import pandapower as pp
import pandas as pd
import pickle

from ev2gym.models.grid_utility.grid_tensor import GridTensor
from ev2gym.models.grid_utility.grid_utils import create_pandapower_net
from ev2gym.models.data_augment import DataGenerator, get_pv_load

import pkg_resources


class PowerGrid():
    """
    配电网子环境：
    - 根据配置选择潮流求解器（Laurent 张量法 / PandaPower）
    - 生成或接收负荷/光伏数据（包含回放支持）
    - 对外提供 reset / step 接口给 EV2Gym 主环境使用
    """

    def __init__(self,
                 env_config,
                 env,
                 pv_profile=None
                 ) -> None:
        """
        初始化配电网子环境。

        参数：
            env_config: 配电网相关配置（求解器、网络文件、仿真长度、步长等）
            env: 引用上层 EV2Gym 环境（读取时间、步长、配置等）
            pv_profile: 光伏曲线的类型/名称，可由 get_pv_load 使用
        """
        self.config = env_config
        self.env = env

        self.algorithm = self.config['pf_solver']          # 'Laurent' 或 'PandaPower'
        self.network_info = self.config['network_info']
        self.s_base = self.network_info['s_base']
        self.pf = self.network_info.get('power_factor', 0.95)  # 功率因数（缺省 0.95）

        # 读取节点信息（包含 slack 节点），node_num 为总节点数
        network_bus_info = pd.read_csv(self.network_info['bus_info_file'])
        self.node_num = len((network_bus_info.NODES))

        # 根据算法选择网络模型
        if self.algorithm == "Laurent":
            # Laurent 张量法（稀疏导纳张量）
            self.net = GridTensor(self.network_info['bus_info_file'],
                                  self.network_info['branch_info_file'])
            self.net.Q_file = np.zeros(self.node_num - 1)  # 预分配无功占位
            self.dense_Ybus = self.net._make_y_bus().toarray()

        elif self.algorithm == "PandaPower":
            # PandaPower 网络
            self.net = create_pandapower_net(self.network_info)
        else:
            raise ValueError("pf_solver 无效，请选择 'Laurent' 或 'PandaPower'。")

        # 当前版本仅支持 15 分钟步长（与内置数据生成/回放对齐）
        assert self.config['timescale'] == 15, "当 simulate_grid=True 时，仅支持 15 分钟步长！"

        # 载入数据增强器（预打包的采样器，用于生成负荷）
        data_generator = pkg_resources.resource_filename('ev2gym', 'data/augmentor.pkl')
        with open(data_generator, "rb") as f:
            self.data_generator = CustomUnpickler(f).load()

        # 单回合长度（步数）
        self.episode_length = self.config['simulation_length']
        self.pv_profile = pv_profile

    def reset(self, date, load_data, pv_data) -> np.ndarray:
        """
        重置配电网到初始状态，并返回初始 (active_power, reactive_power)。

        参数：
            date: 起始日期时间（用于选择数据段）
            load_data: 若不为 None，则使用回放负荷数据（形状 [T, node_num]）
            pv_data: 若不为 None，则使用回放光伏数据（形状 [T, node_num]）

        返回：
            active_power: 形状 (1, node_num-1)，去除 slack 节点后的各节点有功（kW）
            reactive_power: 形状 (1, node_num-1)，去除 slack 节点后的各节点无功（kvar）
        """
        # 统一默认参数 / 兜底（缺失属性时给出合理默认）
        lm = self.network_info.get('load_multiplier', 1.0)                   # 负荷倍率
        pvals = getattr(self.net, 'p_values', 1.0)                           # 网络标量/向量缩放（无则 1.0）
        pf = getattr(self.net, 'pf', self.pf)                                # 功率因数（优先网络内参数）
        pv_scale = self.network_info.get('pv_scale', 100) / 100.0            # 光伏规模百分比

        # 计算起始时间片索引（15 分钟一片）
        hour = date.hour
        minute = date.minute
        time_slot = hour * 4 + minute // 15
        self.current_step = 0

        # 数据来源：回放 或 生成
        if load_data is not None:
            # 使用回放数据
            self.load_data = load_data
            self.pv_data = pv_data
        else:
            # 生成一段负荷轨迹（长度 = 仿真 + 缓冲）
            self.load_data = self.data_generator.sample_data(
                n_buses=self.node_num,
                n_steps=self.episode_length + 24,
                start_day=date.weekday(),
                start_step=time_slot,
            )
            # 归一化到 [0,1]，再按 pvals 与倍率缩放，并取 1 位小数
            self.load_data = (self.load_data - self.load_data.min()) / (self.load_data.max() - self.load_data.min())
            self.load_data = (self.load_data * pvals * lm).round(1)

            # 生成光伏轨迹（按 profile 与环境），仅当数组有效时才缩放
            self.pv_data = get_pv_load(self.pv_profile, self.env)
            if isinstance(self.pv_data, np.ndarray) and self.pv_data.size > 0:
                self.pv_data = (self.pv_data * pvals * pv_scale).round(1)

        # —— 统一进行“第 0 步”的切片初始化（兼容回放与生成两种路径）——
        # 第 0 步：去掉 slack 节点后的有功（kW）
        load_slice = self.load_data[self.current_step, 1:self.node_num].reshape(1, -1)
        self.active_power = load_slice.copy()

        # 第 0 步：无功（按功率因数估算），并取 1 位小数
        self.reactive_power = (self.active_power * pf).round(1)

        # 对齐光伏：若为空则全 0；若列数不足则右侧补 0
        if isinstance(self.pv_data, np.ndarray) and self.pv_data.size > 0:
            need_cols = self.node_num - 1
            cur_cols = self.pv_data.shape[1]
            if cur_cols < need_cols:
                pad = np.zeros((self.pv_data.shape[0], need_cols - cur_cols))
                pv_aligned = np.hstack([self.pv_data, pad])
            else:
                pv_aligned = self.pv_data[:, :need_cols]
            pv_slice = pv_aligned[self.current_step, :].reshape(1, -1)
        else:
            pv_slice = np.zeros_like(self.active_power)

        # 扣除光伏（约定 pv_slice 为正表示“发电”，在负荷侧做减法）
        self.active_power -= pv_slice

        return self.active_power, self.reactive_power

    def step(self, actions: np.ndarray) -> tuple:
        """
        推进一步（单步）潮流，并内部准备下一步的基线。

        参数：
            actions: 形状 (1, node_num-1)，各（非 slack）节点来自 EV 的净注入（kW）
                     约定：正值表示“增加负荷侧有功”，直接加到 active_power 上

        返回：
            curr_active: 当前步的各节点有功（1, node_num-1）
            curr_reactive: 当前步的各节点无功（1, node_num-1）
            vm: 电压幅值（p.u.），包含 slack，长度 = node_num
        """
        # 1) 将 EV 注入叠加到当前步有功
        self.active_power += actions

        if getattr(self, "algorithm", "Laurent") == "PandaPower":
            # ---------- PandaPower 分支 ----------
            need = self.node_num - 1  # 非 slack 节点数

            # kW/kvar -> MW/Mvar
            p_mw = np.asarray(self.active_power).reshape(-1)[:need] / 1000.0
            q_mvar = np.asarray(self.reactive_power).reshape(-1)[:need] / 1000.0

            # 对齐 pandapower net.load 的行数
            nloads = len(self.net.load) if hasattr(self.net, "load") else 0
            if nloads > 0:
                if p_mw.size < nloads:
                    p_mw = np.pad(p_mw, (0, nloads - p_mw.size))
                    q_mvar = np.pad(q_mvar, (0, nloads - q_mvar.size))
                elif p_mw.size > nloads:
                    p_mw = p_mw[:nloads]
                    q_mvar = q_mvar[:nloads]

                self.net.load.loc[:, "p_mw"] = p_mw
                if "q_mvar" not in self.net.load.columns:
                    self.net.load["q_mvar"] = 0.0
                self.net.load.loc[:, "q_mvar"] = q_mvar

            # 运行潮流：失败时降级（先 results，再 flat，无则回退 1.0 p.u.）
            vm_full = None
            try:
                pp.runpp(self.net, init="results", enforce_q_lims=True)
            except Exception as e1:
                print(f"[PandaPower] runpp (results) 失败: {e1} -> 尝试 flat / 取消无功限")
                try:
                    pp.runpp(self.net, init="flat", enforce_q_lims=False, max_iteration=50)
                except Exception as e2:
                    print(f"[PandaPower] runpp (flat) 仍失败: {e2} -> 回退 1.0 p.u.")
                    vm_full = np.ones(self.node_num, dtype=float)

            # 成功则读取电压；vm_full 长度 == node_num（含 slack）
            if vm_full is None:
                vm_all = self.net.res_bus.vm_pu.values
                slack_vm = float(vm_all[0]) if vm_all.size > 0 else 1.0
                vm_no_slack = vm_all[1:1 + need]
                vm_full = np.concatenate(([slack_vm], vm_no_slack))

            self.solution = {"vm": vm_full}
            vm = vm_full.reshape(-1)

        else:
            # ---------- Laurent 张量法分支 ----------
            self.solution = self.net.run_pf(
                active_power=self.active_power,
                reactive_power=self.reactive_power,
                step=self.current_step,
            )
            vm = np.asarray(self.solution["vm"]).reshape(-1)

        # —— 在返回“当前步”结果之前，先把下一步的基线准备好（内部推进）——
        curr_active = self.active_power.copy()
        curr_reactive = self.reactive_power.copy()

        # 推进内部时间步
        self.current_step += 1
        next_idx = min(self.current_step, self.load_data.shape[0] - 1)

        # 下一个时刻的基线有功/无功（去掉 slack 节点）
        load_slice = self.load_data[next_idx, 1:self.node_num].reshape(1, -1)
        reactive = (load_slice * self.pf).round(1)

        # 下一个时刻 PV 对齐（为空则 0；列不足右补 0）
        if isinstance(self.pv_data, np.ndarray) and self.pv_data.size > 0:
            need_cols = self.node_num - 1
            cur_cols = self.pv_data.shape[1]
            if cur_cols < need_cols:
                pad = np.zeros((self.pv_data.shape[0], need_cols - cur_cols))
                pv_aligned = np.hstack([self.pv_data, pad])
            else:
                pv_aligned = self.pv_data[:, :need_cols]
            pv_slice = pv_aligned[next_idx, :].reshape(1, -1)
        else:
            pv_slice = np.zeros_like(load_slice)

        # 更新“下一步基线”到内部状态（负荷 - 光伏）
        self.active_power = load_slice - pv_slice
        self.reactive_power = reactive

        # 返回“当前步”的 (P, Q, vm)
        return curr_active, curr_reactive, vm


class CustomUnpickler(pickle.Unpickler):
    """
    为打包的数据增强器（augmentor.pkl）修正模块路径，
    以便跨包加载（把 __main__ 替换为真实模块路径）。
    """
    def find_class(self, module, name):
        if module == "__main__":
            module = "ev2gym.models.data_augment"
        return super().find_class(module, name)


def power_flow_tensor_constant_power(K,
                                     L,
                                     S,
                                     v0,
                                     ts,
                                     nb,
                                     iterations,
                                     tolerance
                                     ):
    """
    常功率负荷的张量潮流（Laurent 分支使用）。

    参数：
        K (np.ndarray): 常量矩阵 K
        L (np.ndarray): 常量矩阵 L
        S (np.ndarray): 复功率（nb-1 个节点 × ts 个时间步）
        v0 (np.ndarray): 初始电压（nb-1 × ts）
        ts (int): 时间步数
        nb (int): 节点总数（含 slack）
        iterations (int): 最大迭代次数
        tolerance (float): 收敛阈值

    返回：
        (v0, iteration): 最终电压矩阵与迭代步数
    """
    iteration = 0
    tol = np.inf
    S = S.T
    v0 = v0.T

    LAMBDA = np.zeros((nb - 1, ts)).astype(np.complex128)
    Z = np.zeros((nb - 1, ts)).astype(np.complex128)
    voltage_k = np.zeros((nb - 1, ts)).astype(np.complex128)

    while iteration < iterations and tol >= tolerance:
        # Hadamard 乘积：LAMBDA = conj(S / v0)
        LAMBDA = np.conj(S * (1 / (v0)))
        # 线性变换
        Z = K @ LAMBDA
        # 广播求和（张量法结构）：Z + L
        voltage_k = Z + L
        # 收敛性度量：电压模的最大变化
        tol = np.max(np.abs(np.abs(voltage_k) - np.abs(v0)))
        v0 = voltage_k
        iteration += 1

    # 还原原始形状（ts × (nb-1)）
    S = S.T
    v0 = v0.T
    return v0, iteration
