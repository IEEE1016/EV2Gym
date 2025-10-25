'''
The following code is based on the implementation of https://github.com/ShengrenHou/RL-ADN

Cite as:
Shengren Hou, Shuyi Gao, Weijie Xia, Edgar Mauricio Salazar Duque, Peter Palensky, Pedro P. Vergara,
RL-ADN: A high-performance Deep Reinforcement Learning environment for optimal Energy Storage Systems dispatch in active distribution networks, Energy and AI,
Volume 19, 2025, 100457, ISSN 2666-5468, https://doi.org/10.1016/j.egyai.2024.100457
'''

import copy as cp
import numpy as np
import pandapower as pp
import pandas as pd
import pickle
import time

from ev2gym.models.grid_utility.grid_tensor import GridTensor
from ev2gym.models.grid_utility.grid_utils import create_pandapower_net
from ev2gym.models.data_augment import DataGenerator, get_pv_load

import pkg_resources


class PowerGrid():
    """
        Custom Environment for Power Network Management.

        The environment simulates a power network, and the agent's task is to
        manage this network by controlling the batteries attached to various nodes.

        """

    def __init__(self,
                 env_config,
                 env,
                 pv_profile=None
                 ) -> None:

        self.config = env_config
        self.env = env

        self.algorithm = self.config['pf_solver']
        self.network_info = self.config['network_info']
        self.s_base = self.network_info['s_base']

        network_bus_info = pd.read_csv(self.network_info['bus_info_file'])
        self.node_num = len((network_bus_info.NODES))

        # Conditional initialization of the distribution network based on the chosen algorithm
        if self.algorithm == "Laurent":
            # Logic for initializing with GridTensor
            self.net = GridTensor(self.network_info['bus_info_file'],
                                  self.network_info['branch_info_file'])
            self.net.Q_file = np.zeros(self.node_num-1)
            self.dense_Ybus = self.net._make_y_bus().toarray()

        elif self.algorithm == "PandaPower":
            # Logic for initializing with PandaPower
            self.net = create_pandapower_net(self.network_info)
        else:
            raise ValueError(
                "Invalid algorithm choice. Please choose 'Laurent' or 'PandaPower'.")

        assert self.config['timescale'] == 15, "Only 15 minutes timescale is supported with the simulate_grid=True !!!"

        data_generator = pkg_resources.resource_filename(
            'ev2gym', 'data/augmentor.pkl')

        with open(data_generator, "rb") as f:
            self.data_generator = CustomUnpickler(f).load()

        # self.episode_length: int = 24 * 60 / self.data_manager.time_interval
        self.episode_length = self.config['simulation_length']

        self.pv_profile = pv_profile

        # self.reset(date, None, None)

    def reset(self, date, load_data, pv_data) -> np.ndarray:
        """
        Reset the environment to its initial state and return the initial state.
        """
         # ---- PandaPower 兼容兜底：标准 net 没有 p_values，就按 1.0 处理 ----
        # ---- 统一默认参数 / 兜底 ----
        lm = self.network_info.get('load_multiplier', 1.0)
        pvals = getattr(self.net, 'p_values', 1.0)                       # pandapowerNet 没该属性时按 1.0
        pf = getattr(self.net, 'pf', self.network_info.get('power_factor', 0.95))
        pv_scale = self.network_info.get('pv_scale', 100) / 100.0

        hour = date.hour
        minute = date.minute
        time_slot = hour * 4 + minute // 15
        self.current_step = 0

        if load_data is not None:
            self.load_data = load_data
            self.pv_data = pv_data
        else:
            self.load_data = self.data_generator.sample_data(n_buses=self.node_num,
                                                             n_steps=self.episode_length + 24,
                                                             start_day=date.weekday(),
                                                             start_step=time_slot,
                                                             )
            # normalize active power profile data from 0 to 1
            self.load_data = (self.load_data - self.load_data.min()) / \
                (self.load_data.max() - self.load_data.min())
            
            self.load_data = self.load_data * pvals * lm

            self.load_data = self.load_data.round(1)

            self.pv_data = get_pv_load(self.pv_profile,
                                       self.env)
            # 只有在 pv_data 非空时才缩放；否则保持为 None 或空
            if isinstance(self.pv_data, np.ndarray) and self.pv_data.size > 0:
             self.pv_data = (self.pv_data * pvals * pv_scale).round(1)

            # 负荷切片（形状 1 x (node_num-1)）
            load_slice = self.load_data[self.current_step, 1:self.node_num].reshape(1, -1)
            self.active_power = load_slice.copy()

            # reactive = active * pf
            self.reactive_power = (self.active_power * pf).round(1)

           # 形状安全的 PV 切片：为空就用全 0；列数不足就右侧补 0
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

            # 扣除 PV
            self.active_power -= pv_slice


        return self.active_power, self.reactive_power

    def step(self, actions: np.ndarray) -> tuple:
        self.active_power += actions

        if getattr(self, "algorithm", "Laurent") == "PandaPower":
            import numpy as np
            import pandapower as pp

            need = self.node_num - 1  # 非 slack 节点数

            # kW/kvar -> MW/Mvar
            p_mw = np.asarray(self.active_power).reshape(-1)[:need] / 1000.0
            q_mvar = np.asarray(self.reactive_power).reshape(-1)[:need] / 1000.0

            # 对齐 net.load 行数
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

            # ---- 运行潮流：失败重试，仍失败则降级为 1.0 pu ----
            vm_full = None
            try:
                pp.runpp(self.net, init="results", enforce_q_lims=True)
            except Exception as e1:
                print(f"[PandaPower] runpp (results) failed: {e1} -> retry with flat/no q-lims")
                try:
                    pp.runpp(self.net, init="flat", enforce_q_lims=False, max_iteration=50)
                except Exception as e2:
                    print(f"[PandaPower] runpp (flat) failed: {e2} -> fallback to 1.0 pu")
                    vm_full = np.ones(self.node_num, dtype=float)

            # 成功时取电压并补回 slack，使长度==node_num
            if vm_full is None:
                vm_all = self.net.res_bus.vm_pu.values         # 含 slack
                slack_vm = float(vm_all[0]) if vm_all.size > 0 else 1.0
                vm_no_slack = vm_all[1:1 + need]
                vm_full = np.concatenate(([slack_vm], vm_no_slack))

            self.solution = {"vm": vm_full}
            vm = vm_full.reshape(-1)

        else:
            # Laurent 分支保持原样
            self.solution = self.net.run_pf(
                active_power=self.active_power,
                reactive_power=self.reactive_power,
                step=self.current_step,
            )
            vm = np.asarray(self.solution["vm"]).reshape(-1)

        return self.active_power, self.reactive_power, vm



        v = self.solution["v"]
        v_totall = np.insert(v, 0, 1)
        vm_pu_after_control = cp.deepcopy(abs(v_totall))

        self.current_step += 1

        active_power = cp.copy(self.load_data[self.current_step, :])
        pv_data = cp.copy(self.pv_data[self.current_step, :])

        self.active_power = (active_power)[1:self.node_num].reshape(1, -1)
        self.reactive_power = self.active_power * pf
        self.reactive_power = self.reactive_power.round(1)
        self.active_power -= (pv_data)[1:self.node_num].reshape(1, -1)

        return self.active_power, self.reactive_power, vm_pu_after_control


class CustomUnpickler(pickle.Unpickler):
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
    Performs the tensor-based power flow calculation for constant power loads.

    Parameters:
    K (np.ndarray): Matrix K.
    L (np.ndarray): Matrix L.
    S (np.ndarray): Power values.
    v0 (np.ndarray): Initial voltage values.
    ts (int): Number of time steps.
    nb (int): Number of buses.
    iterations (int): Maximum number of iterations.
    tolerance (float): Convergence tolerance.

    Returns:
    tuple: Tuple containing the final voltage values and the number of iterations performed.
    """
    iteration = 0
    tol = np.inf
    S = S.T
    v0 = v0.T

    LAMBDA = np.zeros((nb - 1, ts)).astype(np.complex128)
    Z = np.zeros((nb - 1, ts)).astype(np.complex128)
    voltage_k = np.zeros((nb - 1, ts)).astype(np.complex128)

    while iteration < iterations and tol >= tolerance:

        # Hadamard product ( (nb-1) x ts)
        LAMBDA = np.conj(S * (1 / (v0)))  # + epsilon
        Z = K @ LAMBDA  # Matrix ( (nb-1) x ts )
        # This is a broadcasted sum dim => ( (nb-1) x ts  +  (nb-1) x 1 => (nb-1) x ts )
        voltage_k = Z + L
        tol = np.max(np.abs(np.abs(voltage_k) - np.abs(v0)))
        v0 = voltage_k
        iteration += 1

    S = S.T  # Recover the original shape of the power
    v0 = v0.T  # Recover the original shape of the power

    return v0, iteration
