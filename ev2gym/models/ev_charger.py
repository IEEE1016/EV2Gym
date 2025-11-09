'''
EV_Charger 类：表示环境中的电动汽车充电桩（含多端口、双向充放电、利润统计等）
'''

import numpy as np
import math


class EV_Charger:
    '''
    属性（Attributes）:
        - id: 充电桩唯一标识
        - connected_bus: 连接的母线编号
        - connected_transformer: 连接的变压器编号
        - geo_location: 地理位置（可选）
        - n_ports: 端口数量
        - charger_type: 充电类型（"AC" 或 "DC"）
        - bi_directional: 是否支持 V2G（本类通过电流为负实现放电）
        - timescale: 仿真步长（分钟）
        - verbose: 是否打印调试信息

    运行状态（Status variables）:
        - current_power_output: 本步桩总功率（kW，充电为正，放电为负；已换算为功率）
        - evs_connected: 每个端口连接的 EV（None 表示无车）
        - n_evs_connected: 当前连接的 EV 数
        - current_step: 当前仿真步
        - current_total_amps: 本步所有端口的电流和（A）
        - current_signal: 每个端口下达的电流指令（A）

    统计量（Statistics）:
        - total_energy_charged / total_energy_discharged: 累计充/放电量（kWh）
        - total_profits: 累计利润（€/kWh * kWh）
        - total_evs_served: 累计服务 EV 数
        - total_user_satisfaction: 累计满意度
        - all_user_satisfaction: 历次满意度列表

    方法（Methods）:
        - reset: 重置桩状态与统计
        - step: 执行一仿真步（按动作分配电流 → 调 EV.step → 汇总利润与统计）
        - spawn_ev: 将一辆 EV 接入桩的空端口
    '''

    def __init__(self,
                 id,
                 connected_bus,
                 connected_transformer,
                 geo_location=None,
                 min_charge_current=0,     # A
                 max_charge_current=56,    # A
                 min_discharge_current=0,  # A（阈值：小于该幅度视为 0）
                 max_discharge_current=-56,# A（放电为负号）
                 voltage=230,              # V（线电压）
                 n_ports=2,
                 charger_type="AC",        # "AC" 或 "DC"
                 phases=3,
                 timescale=5,
                 verbose=False):

        self.id = id

        # 电网连接属性
        self.connected_bus = connected_bus
        self.connected_transformer = connected_transformer
        self.geo_location = geo_location

        # 技术参数
        self.n_ports = n_ports
        self.charger_type = charger_type
        self.timescale = timescale

        self.min_charge_current = min_charge_current
        self.max_charge_current = max_charge_current
        self.min_discharge_current = min_discharge_current
        self.max_discharge_current = max_discharge_current
        self.phases = phases
        self.voltage = voltage

        # 运行状态
        self.current_power_output = 0
        self.evs_connected = [None] * n_ports
        self.n_evs_connected = 0
        self.current_step = 0
        self.current_charge_price = 0
        self.current_discharge_price = 0
        self.current_total_amps = 0
        self.current_signal = [0] * n_ports

        # 统计量
        self.total_energy_charged = 0
        self.total_energy_discharged = 0
        self.total_profits = 0
        self.total_evs_served = 0
        self.total_user_satisfaction = 0
        self.all_user_satisfaction = []
        self.verbose = verbose

    def reset(self):
        '''重置充电桩状态与统计'''
        self.current_power_output = 0
        self.current_total_amps = 0
        self.evs_connected = [None] * self.n_ports
        self.n_evs_connected = 0
        self.current_step = 0

        self.total_energy_charged = 0
        self.total_energy_discharged = 0
        self.total_profits = 0
        self.total_evs_served = 0
        self.total_user_satisfaction = 0
        self.all_user_satisfaction = []

    def step(self, actions, charge_price, discharge_price):
        '''
        单步推进：根据每个端口的动作（电流比例 ∈ [-1,1]）与价格，更新桩与 EV。
        Inputs:
            - actions: 长度 = n_ports 的列表，值域 [-1,1]（>0 充电；<0 放电；0 保持）
                       实际电流 = |action| * (max_charge_current 或 |max_discharge_current|)
            - charge_price / discharge_price: 本步充/放电电价（€/kWh）
        Outputs:
            - profit: 本步利润（含充/放电收益）
            - user_satisfaction: 本步离站 EV 的满意度列表
            - invalid_action_punishment: 向无车端口下达非零动作的惩罚计数
            - departing_evs: 本步离站的 EV 列表
        '''
        profit = 0
        user_satisfaction = []
        self.current_power_output = 0
        self.current_total_amps = 0
        self.current_charge_price = charge_price
        self.current_discharge_price = discharge_price
        self.current_signal = []

        assert (len(actions) == self.n_ports)

        # 若端口无车，动作强制置 0，并统计“无效动作惩罚”
        invalid_action_punishment = 0
        for i in range(len(actions)):
            if self.evs_connected[i] is None:
                actions[i] = 0
                invalid_action_punishment += 1

        # 归一化：若动作和 > 1（过量充）或 < -1（过量放），按比例缩放至 ±1
        if sum(actions) > 1:
            normalized_actions = [action / sum(actions) for action in actions]
        elif sum(actions) < -1:
            normalized_actions = [- action / sum(actions) for action in actions]
        else:
            normalized_actions = actions

        if self.verbose:
            print(f'CS {self.id} normalized actions: {normalized_actions}')

        # 遍历端口并推进 EV
        for i, action in enumerate(normalized_actions):
            actual_energy = 0
            action = round(action, 5)
            assert (-1 <= action <= 1), f'Action {action} is not in range [-1,1]'

            amps = 0
            if action == 0 and self.evs_connected[i] is not None:
                # 动作为 0：让 EV 以 0A 前进一步（便于内部指标更新）
                actual_energy, actual_amps = self.evs_connected[i].step(amps, self.voltage)

            elif action > 0:
                # 充电：电流 = action * I_max^charge（不足最小阈值则置零）
                amps = action * self.max_charge_current
                if amps < self.min_charge_current - 0.01:
                    amps = 0

                actual_energy, actual_amps = self.evs_connected[i].step(
                    amps, self.voltage, phases=self.phases, type=self.charger_type)

                profit += abs(actual_energy) * charge_price          # € = kWh * €/kWh
                self.total_energy_charged += abs(actual_energy)      # 统计充电量
                self.current_power_output += actual_energy * 60 / self.timescale  # kW
                self.current_total_amps += actual_amps

            elif action < 0:
                # 放电：电流 = action * |I_max^discharge|（注意 action<0，结果为负）
                amps = action * abs(self.max_discharge_current)
                # 放电幅度若不超过“最小放电阈值”，则钳到最小阈值（负向）
                if amps > self.min_discharge_current - 0.01:
                    amps = self.min_discharge_current

                actual_energy, actual_amps = self.evs_connected[i].step(
                    amps, self.voltage, phases=self.phases, type=self.charger_type)

                profit += abs(actual_energy) * discharge_price       # 放电收益
                self.total_energy_discharged += abs(actual_energy)   # 统计放电量
                self.current_power_output += actual_energy * 60 / self.timescale
                self.current_total_amps += actual_amps

            # 记录端口指令（A）
            self.current_signal.append(amps)

            # 简单保护：端口电流总和不得超过最大充电电流
            if self.current_total_amps - 0.0001 > self.max_charge_current:
                raise Exception(
                    f'sum of amps {self.current_total_amps} is higher than max charge current {self.max_charge_current}')

        self.total_profits += profit

        # 检查离站：收集满意度、移除 EV、累加统计
        departing_evs = []
        for i, ev in enumerate(self.evs_connected):
            if ev is not None:
                if ev.is_departing(self.current_step) is not None:
                    # 可选：计算退化 ev.get_battery_degradation()
                    self.evs_connected[i] = None
                    self.n_evs_connected -= 1
                    self.total_evs_served += 1

                    ev_user_satisfaction = ev.get_user_satisfaction()
                    self.total_user_satisfaction += ev_user_satisfaction
                    user_satisfaction.append(ev_user_satisfaction)
                    self.all_user_satisfaction.append(ev_user_satisfaction)

                    departing_evs.append(ev)
                    if self.verbose:
                        print(f'- EV {ev.id} is departing from CS {self.id}'
                              f' port {i} with user satisfaction {ev_user_satisfaction}'
                              f' (SoC: {ev.get_soc()*100: 6.1f}%)')

        self.current_step += 1
        return profit, user_satisfaction, invalid_action_punishment, departing_evs

    def __str__(self) -> str:
        '''友好的日志打印'''
        if self.total_evs_served == 0:
            user_satisfaction_str = ' Avg. Sat.:  - '
        else:
            user_satisfaction_str = f' Avg. Sat.: {self.get_avg_user_satisfaction()*100: 3.1f}%'
        return (f'CS{self.id:3d}: '
                f' Served {self.total_evs_served:4d} EVs'
                f'{user_satisfaction_str}'
                f' in {self.current_step: 4d} steps'
                f' |{self.total_profits: 7.1f} € |'
                f' +{self.total_energy_charged: 5.1f} /'
                f' -{self.total_energy_discharged: 5.1f} kWh')

    def get_max_power(self):
        '''桩最大充电功率（kW）= I_max * V * sqrt(phases) / 1000'''
        return self.max_charge_current * self.voltage * math.sqrt(self.phases) / 1000

    def get_min_charge_power(self):
        '''最小充电功率（kW）'''
        return self.min_charge_current * self.voltage * math.sqrt(self.phases) / 1000

    def get_min_power(self):
        '''最大放电功率（kW，负数）= I_max^discharge * V * sqrt(phases) / 1000'''
        return self.max_discharge_current * self.voltage * math.sqrt(self.phases) / 1000

    def get_avg_user_satisfaction(self):
        '''平均满意度（无 EV 服务则为 0）'''
        if self.total_evs_served == 0:
            return 0
        else:
            return self.total_user_satisfaction / self.total_evs_served

    def spawn_ev(self, ev):
        '''
        将一辆 EV 接入空端口：
        - 赋予其端口内 id（ev.id=端口索引）
        - 更新连接计数
        - 计算 AFAP 假设下的最高可达能量（供满意度上界参考）
        '''
        assert (self.n_evs_connected < self.n_ports)

        index = self.evs_connected.index(None)
        ev.id = index
        self.evs_connected[index] = ev
        self.n_evs_connected += 1

        # 计算“尽快充满”(AFAP)情形下的可达能量上界
        ev.calculate_max_energy_with_AFAP(self.get_max_power())

        if self.verbose:
            print(f'+ EV connected to Charger {self.id} at port {index}'
                  f' leaving at {ev.time_of_departure}'
                  f' SoC {ev.get_soc()*100:.1f}%')

        return index
