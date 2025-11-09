'''
EV 类：表示环境中的单辆电动汽车（Electric Vehicle）
- 采用“两阶段”电池模型（参考 ACN-Sim），支持交流充/放电、效率、容量退化等。
'''

import numpy as np
import warnings
import math
from typing import Tuple, Union


class EV():
    '''
    该类用于在环境中表示一辆 EV。
    两阶段电池模型改编自：
    https://github.com/zach401/acnportal/blob/master/acnportal/acnsim/models/battery.py#L186

    Attributes（主要属性）:
        - id: 该 EV 在其所属充电站内的唯一标识（per CS 唯一）
        - location: 该 EV 所在的充电站 id
        - battery_capacity_at_arrival: 到站时电量（kWh）
        - time_of_arrival: 到站时刻（仿真步）
        - time_of_departure: 最早离站时刻（仿真步）
        - desired_capacity: 离站目标容量（kWh）；若 None，默认等于电池容量（满电）
        - battery_capacity: 电池额定容量（kWh）
        - min_battery_capacity: 最低可用容量（kWh）
        - min_emergency_battery_capacity: “紧急”容量阈值（kWh）—低于该值记入风险指标
        - max_ac_charge_power / min_ac_charge_power: 交流充电功率上下限（kW）
        - max_dc_charge_power: 直流最大充电功率（kW）（当前未实现 DC 路径）
        - max_discharge_power / min_discharge_power: 放电功率上下限（kW）（放电为负）
        - ev_phases: 车辆可用相数上限（与桩相数共同决定电流—功率转换）
        - transition_soc: 两阶段模型的转折 SoC（<1 时中高 SoC 区域降额）
        - transition_soc_multiplier: 转折段的衰减强度因子
        - charge_efficiency / discharge_efficiency: 充/放效率（可为常数或按电流档位的 dict）
        - timescale: 仿真步长（分钟）

    Status variables（状态量）:
        - current_capacity: 当前容量（kWh）
        - current_energy: 本步“能量变化”（kWh，充电为 +，放电为 -）
        - actual_current: 实际电流（A，充电 +，放电 -）
        - charging_cycles: 充放电“开关”计数（用于退化等统计）
        - previous_power: 上一步功率信号（用于判断是否发生极性变化）
        - required_energy: 为达目标尚需能量（kWh）（正值表示缺口）
        - total_energy_exchanged: 历史累计能量交换（kWh）（带符号）
        - abs_total_energy_exchanged: 累计能量交换的绝对值（kWh）（用于退化）
        - historic_soc: 历史 SoC 序列（含当前步）
        - active_steps: 本步是否有电流（1/0，用于退化计算）
        - calendar_loss / cyclic_loss: 日历与循环退化估计（无量纲）

    Methods（核心方法）:
        - reset: 将 EV 状态重置到到站时
        - step: 根据桩给定电流/电压推进一步，内部调用 _charge/_discharge
        - _charge: 两阶段线性电池模型的“充电”实现（基于 SoC 域的计算）
        - _discharge: 放电逻辑（带效率、阈值裁剪）
        - calculate_max_energy_with_AFAP: 以“尽快充满”假设计算可达的最大能量（用于满意度）
        - get_battery_degradation: 简化版退化模型（日历/循环）
    '''

    def __init__(self,
                 id,
                 location,
                 battery_capacity_at_arrival,
                 time_of_arrival,
                 time_of_departure,
                 desired_capacity=None,  # kWh
                 battery_capacity=50,  # kWh
                 min_battery_capacity=10,  # kWh
                 min_emergency_battery_capacity=25,  # kWh
                 max_ac_charge_power=22,  # kW
                 min_ac_charge_power=0,  # kW
                 max_dc_charge_power=50,  # kW
                 max_discharge_power=-22,  # kW（放电为负）
                 min_discharge_power=0,  # kW（放电最小幅度，正数作为阈值参与判断）
                 ev_phases=3,
                 transition_soc=0.8,
                 transition_soc_multiplier=1,
                 charge_efficiency=1,  # 可为常数或 {电流档位: 效率百分比}
                 discharge_efficiency=1,  # 同上
                 timescale=5,
                 ):

        # 基本信息
        self.id = id
        self.location = location
        self.timescale = timescale

        # 仿真时序与目标
        self.time_of_arrival = time_of_arrival
        self.time_of_departure = time_of_departure
        self.desired_capacity = battery_capacity if desired_capacity is None else desired_capacity
        self.battery_capacity_at_arrival = battery_capacity_at_arrival  # kWh

        # 电池/功率能力
        self.battery_capacity = battery_capacity
        self.min_battery_capacity = min_battery_capacity
        self.min_emergency_battery_capacity = min_emergency_battery_capacity
        self.max_ac_charge_power = max_ac_charge_power
        self.min_ac_charge_power = min_ac_charge_power
        self.max_discharge_power = max_discharge_power
        self.min_discharge_power = min_discharge_power
        self.max_dc_charge_power = max_dc_charge_power
        self.transition_soc = transition_soc
        self.transition_soc_multiplier = transition_soc_multiplier
        self.ev_phases = ev_phases

        self.charge_efficiency = charge_efficiency
        self.discharge_efficiency = discharge_efficiency

        # 运行时状态
        self.current_capacity = battery_capacity_at_arrival  # kWh
        self.prev_capacity = self.current_capacity
        self.current_energy = 0  # kWh（本步能量增量）
        self.actual_current = 0  # A
        self.charging_cycles = 0
        self.previous_power = 0
        self.required_energy = self.battery_capacity - self.battery_capacity_at_arrival
        self.total_energy_exchanged = 0
        self.max_energy_AFAP = 0
        self.min_emergency_battery_capacity_metric = 0  # 低于紧急阈值的计数

        # 退化指标
        self.abs_total_energy_exchanged = 0
        self.historic_soc = []
        self.active_steps = []

        self.calendar_loss = 0
        self.cyclic_loss = 0

    def reset(self):
        '''重置 EV 到到站状态（供环境 reset/车辆到达时调用）'''
        self.current_capacity = self.battery_capacity_at_arrival
        self.prev_capacity = self.current_capacity
        self.current_energy = 0
        self.actual_current = 0
        self.charging_cycles = 0
        self.previous_power = 0
        self.required_energy = self.battery_capacity - self.battery_capacity_at_arrival
        self.total_energy_exchanged = 0
        self.c_lost = 0
        self.max_energy_AFAP = 0
        self.min_emergency_battery_capacity_metric = 0

        self.abs_total_energy_exchanged = 0
        self.historic_soc = []
        self.active_steps = []

        self.calendar_loss = 0
        self.cyclic_loss = 0

    def step(self, amps, voltage, phases=1, type='AC') -> Tuple[float, float]:
        '''
        根据桩给定的“电流（A）/电压（V）/相数”推进一仿真步。
        Inputs:
            - amps: 充放电电流（A），>0 充电，<0 放电
            - voltage: 线电压（V）
            - phases: 相数
            - type: 'AC' / 'DC'（当前仅实现 AC）
        Outputs:
            - current_energy (kWh): 本步能量变化（充电为 +，放电为 -）
            - actual_current (A): 实际电流（可能因限幅、效率而不同于输入）
        '''
        if type == 'DC':
            raise NotImplementedError

        # 小于最小充/放阈值的电流视作 0（避免反复“轻微充/放”造成噪声）
        if amps > 0 and amps < self.min_ac_charge_power * 1000 / (voltage * math.sqrt(phases)):
            amps = 0
        elif amps < 0 and amps > self.min_discharge_power * 1000 / (voltage * math.sqrt(phases)):
            amps = 0

        self.historic_soc.append(self.get_soc())

        if amps == 0:
            self.current_energy = 0
            self.actual_current = 0
            self.active_steps.append(0)
            return 0, 0

        # 若本步与上步极性不同（或上步为 0），认为一次“循环切换”
        if self.previous_power == 0 or (self.previous_power / amps) < 0:
            self.charging_cycles += 1

        phases = min(phases, self.ev_phases)  # 受车辆最大相数限制

        # 按极性调用充电/放电
        if amps > 0:
            self.actual_current = self._charge(amps, voltage, phases)
        elif amps < 0:
            self.actual_current = self._discharge(amps, voltage, phases)

        self.previous_power = self.current_energy

        # 统计量更新（注意：current_energy 为 kWh）
        self.total_energy_exchanged += self.current_energy
        self.abs_total_energy_exchanged += abs(self.current_energy)

        # 容量保留两位小数
        self.current_capacity = self.my_ceil(self.current_capacity, 2)

        self.active_steps.append(1 if self.actual_current != 0 else 0)
        return self.current_energy, self.actual_current

    def my_ceil(self, a, precision=2):
        '''向上取整到指定位数（避免浮点抖动）'''
        return np.true_divide(np.ceil(a * 10**precision), 10**precision)

    def is_departing(self, timestep) -> Union[float, None]:
        '''
        判断该步是否离站：
        - 若未到离站步，返回 None
        - 若到/过离站步，返回用户满意度分数（0~1）
        '''
        if timestep < self.time_of_departure:
            return None
        return self.get_user_satisfaction()

    def get_user_satisfaction(self) -> float:
        '''
        离站时的满意度分数：
        - 若未达目标容量：按 current/desired 比例（<1）
        - 否则为 1
        '''
        if self.current_capacity < self.desired_capacity - 0.001:
            return self.current_capacity / self.desired_capacity
        else:
            return 1

    def min_SoC_when_discharging_metric(self) -> float:
        '''
        放电安全指标：是否未低于“紧急容量阈值”
        - 当前容量 >= 紧急阈值 → 返回 1
        - 否则返回 0（记为风险）
        '''
        return 1 if self.current_capacity >= self.min_emergency_battery_capacity else 0

    def get_soc(self) -> float:
        '''返回 SoC ∈ [0,1]'''
        return (self.current_capacity / self.battery_capacity)

    def __str__(self):
        '''便于日志打印的字符串表示'''
        return f' {self.current_energy*60/self.timescale :5.1f} kWh |' + \
            f' {(self.current_capacity/self.battery_capacity)*100:5.1f} % |' + \
            f't_stay: {self.time_of_arrival}-' + \
            f'{self.time_of_departure} |' + \
            f' {self.max_ac_charge_power}/' + \
            f'{self.max_discharge_power} kW |' + \
            f' {self.battery_capacity} kWh |'

    def _charge(self, amps, voltage, phases=1) -> float:
        '''
        两阶段电池模型的“充电”计算（基于 SoC 域推导，再映射回功率/电流）。
        返回实际电流（A）。
        '''
        assert (amps > 0)

        # 将线电压折算相间（√phases），period=步长分钟
        pilot = amps
        voltage = voltage * math.sqrt(phases)
        period = self.timescale

        # 充电效率：支持 dict（按电流档位配置，值为百分比）
        if isinstance(self.charge_efficiency, dict):
            charge_efficiency = self.charge_efficiency.get(np.round(amps), 1) / 100
        else:
            charge_efficiency = self.charge_efficiency
        assert charge_efficiency > 0, f'charge_efficiency: {charge_efficiency}'

        # 把功率-能量变化换算到 SoC 变化速率（dsoc）
        pilot_dsoc = charge_efficiency * pilot * voltage / 1000 / \
            self.battery_capacity / (60 / period)
        max_dsoc = charge_efficiency * self.max_ac_charge_power / \
            self.battery_capacity / (60 / period)

        # 受最大功率限制
        if pilot_dsoc > max_dsoc:
            pilot_dsoc = max_dsoc

        if self.transition_soc == 1:
            # 无降额（转折点=1），直接累加 SoC
            curr_soc = pilot_dsoc + self.get_soc()
            if curr_soc > 1:
                curr_soc = 1
        else:
            # 具有转折点的降额模型（参考 ACN-Sim）
            pilot_transition_soc = self.transition_soc + (
                pilot_dsoc - max_dsoc
            ) / max_dsoc * (self.transition_soc - 1)

            if self.get_soc() < pilot_transition_soc:
                # 低 SoC 区：可能在本步跨过转折点，使用分段公式
                if 1 <= (pilot_transition_soc - self.get_soc()) / pilot_dsoc:
                    new_soc = pilot_dsoc + self.get_soc()
                else:
                    new_soc = 1 + np.exp(
                        self.transition_soc_multiplier *
                        (pilot_dsoc + self.get_soc() - pilot_transition_soc)
                        / (pilot_transition_soc - 1)
                    ) * (pilot_transition_soc - 1)
            else:
                # 高 SoC 区：指数衰减
                new_soc = 1 + np.exp(self.transition_soc_multiplier * pilot_dsoc /
                                     (pilot_transition_soc - 1)) * (self.get_soc() - 1)

            # 限制本步 dsoc 不超过 pilot 或 max 限
            dsoc_limit = pilot_dsoc if max_dsoc > pilot_dsoc else max_dsoc
            if new_soc - self.get_soc() > dsoc_limit:
                curr_soc = dsoc_limit + self.get_soc()
            else:
                curr_soc = new_soc

        # 将 SoC 增量映射回能量/电流
        dsoc = curr_soc - self.get_soc()
        self.prev_capacity = self.current_capacity
        self.current_capacity = curr_soc * self.battery_capacity
        self.current_energy = dsoc * self.battery_capacity            # kWh
        self.required_energy = self.required_energy - self.current_energy
        return self.current_energy / (period / 60) * 1000 / voltage   # A

    def _discharge(self, amps, voltage, phases) -> float:
        '''
        放电计算（带效率、阈值裁剪）。返回实际电流（A，负）。
        '''
        assert (amps < 0)

        voltage = voltage * math.sqrt(phases)
        given_power = (amps * voltage / 1000)  # kW（负）
        prev_capacity = self.current_capacity

        # 放电功率上限
        if abs(given_power) > abs(self.max_discharge_power):
            given_power = self.max_discharge_power  # 注意为负

        # 放电效率：支持 dict（按电流档位，值为百分比）
        if isinstance(self.charge_efficiency, dict):
            discharge_efficiency = self.discharge_efficiency.get(np.abs(np.round(amps)), 1) / 100
            assert discharge_efficiency > 0
        else:
            discharge_efficiency = self.discharge_efficiency

        given_energy = given_power * discharge_efficiency * self.timescale / 60  # kWh（负）
        # 不得低于最低容量（min_battery_capacity）
        if self.current_capacity + given_energy < self.min_battery_capacity:
            if self.current_capacity > self.min_battery_capacity:
                self.current_energy = - (self.current_capacity - self.min_battery_capacity)
                given_energy = self.current_energy
                self.prev_capacity = self.current_capacity
                self.current_capacity = self.min_battery_capacity
            else:
                self.current_energy = 0
                given_energy = 0
                self.prev_capacity = self.current_capacity
                self.current_capacity = self.min_battery_capacity
        else:
            self.current_energy = given_energy
            self.prev_capacity = self.current_capacity
            self.current_capacity += given_energy

        # 放电会增加“仍需能量”的缺口（required_energy 变大）
        self.required_energy = self.required_energy + self.current_energy

        # 统计紧急阈值下穿
        if prev_capacity > self.min_emergency_battery_capacity and self.current_capacity < self.min_emergency_battery_capacity:
            self.min_emergency_battery_capacity_metric += 1

        assert given_energy <= 0
        return given_energy * 60 / self.timescale * 1000 / voltage  # A（负）

    def calculate_max_energy_with_AFAP(self, max_cs_power) -> None:
        '''
        AFAP（as fast as possible）最大可达能量估计：
        假设每步都按桩/车能力上限充电，累积到离站或满电，用于“满意度上界”参考。
        '''
        # 受桩能力与车能力共同限制
        if abs(max_cs_power) > abs(self.max_ac_charge_power):
            max_power = self.max_ac_charge_power
        else:
            max_power = max_cs_power

        self.max_energy_AFAP = self.battery_capacity_at_arrival

        # 充电效率（若为 dict，取最大效率）
        if isinstance(self.charge_efficiency, dict):
            max_charge_efficiency = 0
            for _, value in self.charge_efficiency.items():
                if value > max_charge_efficiency:
                    max_charge_efficiency = value
            charge_efficiency = max_charge_efficiency / 100
        else:
            charge_efficiency = self.charge_efficiency

        # 从到站到离站逐步累积
        for _ in range(self.time_of_arrival, self.time_of_departure + 1):
            self.max_energy_AFAP += max_power * charge_efficiency * self.timescale / 60
            self.max_energy_AFAP = self.my_ceil(self.max_energy_AFAP, 2)
            if self.max_energy_AFAP > self.battery_capacity:
                self.max_energy_AFAP = self.battery_capacity
                break

    def get_battery_degradation(self) -> Tuple[float, float]:
        '''
        简化的电池退化估计（返回“日历退化 d_cal, 循环退化 d_cyc”）：
        - 基于平均 SoC、活跃步 SoC 波动（ΔDoD）、累计/仿真通量等近似计算。
        - 该模型用于相对比较，不建议当成工程级精确模型。
        '''
        # 参数（按来源论文常数）
        e0 = 7.543e6
        e1 = 23.75e6
        e2 = 6976

        z0 = 7.348e-3
        z1 = 3.667
        z2 = 7.6e-4
        z3 = 4.081e-3

        b_cap_ah = 2.05   # 单节 Ah（示意）
        b_cap_kwh = 78    # pack 容量（kWh）
        d_dist = 15000    # 年行驶（km）
        b_age = 2*365     # 电池年龄（天）
        G = 0.186         # 能耗（kWh/km）

        # 年龄/仿真时长（天）
        T_acc = b_age
        T_sim = (self.time_of_departure - self.time_of_arrival + 1) * self.timescale / (60*24)

        theta = 298.15  # 温度（K）
        k = 0.8263      # 电压系数
        v_min = 3.3324

        # 补上最终 SoC，计算平均 SoC 与平均电压
        self.historic_soc.append(self.get_soc())
        avg_soc = np.mean(self.historic_soc)
        v_avg = v_min + k * avg_soc

        # 日历退化 d_cal（与电压、时间相关）
        alpha = (e0 * v_avg - e1) * math.exp(-e2 / theta)
        d_cal = alpha * 0.75 * T_sim / (T_acc) ** 0.25

        # 仅统计“活跃步”的 SoC 以估计 ΔDoD（循环退化关键量）
        self.active_steps.append(1)
        filtered_historic_soc = [soc for i, soc in enumerate(self.historic_soc) if self.active_steps[i] == 1]
        avg_filtered_soc = np.mean(filtered_historic_soc)
        delta_DoD = 2 * abs(avg_filtered_soc.repeat(len(filtered_historic_soc)) - filtered_historic_soc).mean()

        v_half_soc = v_min + k * 0.5
        beta = z0 * (v_half_soc - z1) ** 2 + z2 + z3 * delta_DoD

        # 仿真期内通量 Q_sim（Ah）
        Q_sim = (self.abs_total_energy_exchanged / b_cap_kwh) * b_cap_ah
        # 累计通量 Q_acc（Ah）（基于车龄与年行驶）
        Q_acc = 2 * (b_age * (d_dist / 365) * G * b_cap_ah) / b_cap_kwh

        d_cyc = beta * 0.5 * Q_sim / (Q_acc) ** 0.5

        self.calendar_loss = d_cal
        self.cyclic_loss = d_cyc
        return d_cal, d_cyc
