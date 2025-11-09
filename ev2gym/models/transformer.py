'''
Transformer 类：用于在 EV2Gym 环境中建模配电变压器
- 负责记录/约束：最大/最小功率（或电流）曲线、不可调负荷、光伏、需求响应事件
- 在仿真中聚合充电站的功率/电流，并提供过载度量与预测信息
'''
import numpy as np
import math


class Transformer():
    """
    变压器对象（与若干充电站相连）
    """

    def __init__(self,
                 id,                 # 变压器唯一标识
                 env,                # 环境句柄（读配置、步长等）
                 max_power=100,      # 额定最大功率（kW）
                 cs_ids=[],          # 挂接在该变压器上的充电站 id 列表
                 inflexible_load=np.zeros(96),  # 不可调负荷曲线（kW，+ 表示从网取）
                 solar_power=np.zeros(96),      # 光伏发电曲线（kW，通常记为负表示回注）
                 simulation_length=96
                 ):
        """
        初始化：把额定功率换算到电流上下限曲线；准备负荷/光伏/DR 事件等
        """
        self.id = id
        # 将桩配置中的线电压与相数转为等效相间电压（V_line * sqrt(phases)）
        self.voltage = env.config['charging_station']['voltage'] * \
            math.sqrt(env.config['charging_station']['phases'])
        max_current = max_power * 1000 / self.voltage

        # 按仿真长度生成“逐步的”电流/功率上下限（允许后续被 DR 事件修改）
        self.max_current = np.ones(simulation_length) * max_current
        self.min_current = np.ones(simulation_length) * -max_current
        self.max_power  = np.ones(simulation_length) * max_power
        self.min_power  = np.ones(simulation_length) * -max_power

        # 基础曲线
        self.inflexible_load = inflexible_load
        self.solar_power     = solar_power

        self.cs_ids = cs_ids
        self.simulation_length = simulation_length

        # 运行时量
        self.current_amps  = 0      # 当前总电流（A）
        self.current_power = 0      # 当前总功率（kW）= 不可调 + 光伏 + EVs
        self.current_step  = 0

        # 负荷/光伏预测（从配置构造）
        self.inflexible_load_forecast = np.zeros(env.simulation_length)
        if env.config['inflexible_loads']['include']:
            self.normalize_inflexible_loads(env)
            self.generate_inflexible_loads_forecast(env)

        self.pv_generation_forecast = np.zeros(env.simulation_length)
        if env.config['solar_power']['include']:
            self.normalize_pv_generation(env)
            self.generate_pv_generation_forecast(env)

        # 控制器提前得知 DR 事件的步数（通知提前量）
        self.steps_ahead = env.config['demand_response']['notification_of_event_minutes'] // env.timescale

        # 生成 DR（需求响应）事件，并将限额反映到 max_power / max_current
        if env.config['demand_response']['include']:
            self.dr_events = self.generate_demand_response_events(env)
            # 预测也需要与限额一致进行裁剪
            self.inflexible_load_forecast = np.clip(self.inflexible_load_forecast,
                                                    self.min_power,
                                                    self.max_power)
        else:
            self.dr_events = []

    def generate_demand_response_events(self, env) -> None:
        '''
        根据配置随机生成日内 DR 事件：
        - 随机起止时间（分钟→步）
        - 随机容量下调百分比
        - 将对应区间的 max_power/max_current 按比例调小
        - 若不可调负荷已超限，则将限额抬到负荷值并回写最终百分比
        '''
        events_per_day = env.config['demand_response']['events_per_day']
        event_length_minutes_min = env.config['demand_response']['event_length_minutes_min']
        event_length_minutes_max = env.config['demand_response']['event_length_minutes_max']
        event_start_hour_mean    = env.config['demand_response']['event_start_hour_mean']
        event_start_hour_std     = env.config['demand_response']['event_start_hour_std']
        event_capacity_percentage_mean = env.config['demand_response']['event_capacity_percentage_mean']
        event_capacity_percentage_std  = env.config['demand_response']['event_capacity_percentage_std']

        events = []
        for _ in range(events_per_day):
            # 事件时长
            event_length_minutes = env.tr_rng.integers(
                event_length_minutes_min, event_length_minutes_max+1)

            # 起始时间（分钟，截断到 [0, 23*60]），转为步并换算到“相对当前仿真起点”的步
            event_start_hour = env.tr_rng.normal(event_start_hour_mean*60, event_start_hour_std*60)
            event_start_hour = np.clip(event_start_hour, 0, 23*60)
            event_start_step = event_start_hour // env.timescale
            sim_start_step   = (env.sim_date.hour*60 + env.sim_date.minute) // env.timescale
            event_start_step = int(event_start_step - sim_start_step)
            event_end_step   = int(event_start_step + event_length_minutes // env.timescale)

            # 容量下调比例（%）
            capacity_percentage = env.tr_rng.normal(
                event_capacity_percentage_mean, event_capacity_percentage_std)
            capacity_percentage = np.clip(capacity_percentage, 0, 100)

            # 将区间限额按比例下调（功率、电流）
            self.max_power[event_start_step:event_end_step] = \
                self.max_power[event_start_step:event_end_step] * (1 - capacity_percentage/100)
            self.max_current[event_start_step:event_end_step] = \
                self.max_current[event_start_step:event_end_step] * (1 - capacity_percentage/100)

            # 如果不可调负荷仍超过限额，则把限额抬高到负荷峰值，并回算百分比
            if any(self.inflexible_load[event_start_step:event_end_step] >
                   self.max_power[event_start_step:event_end_step]):
                self.max_power[event_start_step:event_end_step] = \
                    self.inflexible_load[event_start_step:event_end_step].max()
                capacity_percentage = 100 * (1 - max(self.inflexible_load[event_start_step:event_end_step]) /
                                             max(self.max_power))

            events.append({'event_start_step': event_start_step,
                           'event_end_step':   event_end_step,
                           'capacity_percentage': capacity_percentage})

        return events

    def get_power_limits(self, step, horizon) -> np.array:
        '''
        控制器可见的未来功率上限（长度 = horizon）：
        - 默认取全局最大 max(self.max_power)
        - 若在“通知提前量 + 事件区间”内，则把对应片段降到事件限额
        '''
        known_max_power = max(self.max_power) * np.ones(horizon)
        power_limit = max(self.max_power)

        for event in self.dr_events:
            if step + self.steps_ahead >= event['event_start_step'] and \
               event['event_end_step'] >= step:

                if step > event['event_start_step']:
                    # 已在事件区间内：从当前位置到事件结束
                    known_max_power[:event['event_end_step']-step] = \
                        power_limit * (1 - event['capacity_percentage']/100)
                else:
                    # 事件还在前方：从“事件开始（相对 step）”到“事件结束（相对 step）”
                    known_max_power[abs(event['event_start_step'] - step):
                                    abs(event['event_end_step']   - step)] = \
                        power_limit * (1 - event['capacity_percentage']/100)
                continue

        # 若 horizon 超过已知上限长度，用最后一个值填充
        if len(known_max_power) < horizon:
            known_max_power = np.append(
                known_max_power,
                np.ones(horizon-len(known_max_power)) * power_limit
            )

        return known_max_power

    def get_load_pv_forecast(self, step, horizon) -> np.array:
        '''
        返回从 step 起未来 horizon 步的负荷与光伏预测（0 位替换为真实当前值）
        不足长度用最后一个预测值外推。
        '''
        load_forecast = self.inflexible_load_forecast[step:step+horizon]
        pv_forecast   = self.pv_generation_forecast[step:step+horizon]

        if step < len(self.inflexible_load_forecast):
            load_forecast[0] = self.inflexible_load[step]
            pv_forecast[0]   = self.solar_power[step]

        if len(load_forecast) < horizon:
            load_forecast = np.append(load_forecast,
                                      np.zeros(horizon-len(load_forecast)) * self.inflexible_load_forecast[-1])
            pv_forecast   = np.append(pv_forecast,
                                      np.zeros(horizon-len(pv_forecast)) * self.pv_generation_forecast[-1])

        return load_forecast, pv_forecast

    def normalize_pv_generation(self, env) -> None:
        '''
        将光伏曲线按配置缩放到与变压器容量同量级：
        - include 为真时，按 multiplier（带 0.1 标准差的正态）缩放
        - 约定光伏记为“负功率”（回注）
        '''
        if env.config['solar_power']['include']:
            mult = env.config['solar_power']['solar_power_capacity_multiplier_mean']
            mult = env.tr_rng.normal(mult, 0.1)
            self.solar_power = -self.solar_power * mult * max(self.max_power)

    def generate_pv_generation_forecast(self, env) -> None:
        '''
        生成光伏预测：均值、标准差按配置为“真实曲线的一定百分比”
        '''
        forecast_uncertainty_mean = env.config['solar_power']['forecast_mean'] / 100 * self.solar_power
        forecast_uncertainty_std  = env.config['solar_power']['forecast_std']  / 100 * self.solar_power

        self.pv_generation_forecast = np.random.normal(
            forecast_uncertainty_mean,
            abs(forecast_uncertainty_std),
            len(self.solar_power))

    def normalize_inflexible_loads(self, env) -> None:
        '''
        将不可调负荷缩放到容量量级，并逐步裁剪在 [min_power, max_power] 内
        '''
        if env.config['inflexible_loads']['include']:
            mult = env.config['inflexible_loads']['inflexible_loads_capacity_multiplier_mean']
            mult = env.tr_rng.normal(mult, 0.1)

            # 缩放到接近最大容量（+ 微小常数避免除零）
            self.inflexible_load = self.inflexible_load * \
                mult * (max(self.max_power) / (self.inflexible_load.max() + 1e-7))

            # 逐步裁剪
            for j in range(env.simulation_length):
                if self.inflexible_load[j] > self.max_power[j]:
                    self.inflexible_load[j] = self.max_power[j]
                elif self.inflexible_load[j] < self.min_power[j]:
                    self.inflexible_load[j] = self.min_power[j]

        # 同步生成预测
        self.generate_inflexible_loads_forecast(env)

    def generate_inflexible_loads_forecast(self, env) -> None:
        '''
        生成不可调负荷预测：均值/方差按配置为“真实曲线的百分比”，并裁剪在容量上下限内
        '''
        forecast_uncertainty_mean = env.config['inflexible_loads']['forecast_mean'] / 100 * self.inflexible_load
        forecast_uncertainty_std  = env.config['inflexible_loads']['forecast_std']  / 100 * self.inflexible_load

        self.inflexible_load_forecast = np.random.normal(
            forecast_uncertainty_mean,
            forecast_uncertainty_std,
            len(self.inflexible_load))

        self.inflexible_load_forecast = np.clip(self.inflexible_load_forecast,
                                                self.min_power,
                                                self.max_power)

    def reset(self, step) -> None:
        '''
        将“当前步”的功率、电流重置为：不可调负荷 + 光伏
        '''
        self.current_step = step
        self.current_power = self.inflexible_load[step] + self.solar_power[step]
        self.current_amps  = (self.current_power * 1000) / self.voltage

    def step(self, amps, power) -> None:
        '''
        汇总来自充电站的“本步电流与功率”增量
        - 在环境中：每个充电站推进后，会把自己的总电流/功率贡献到连接的变压器
        '''
        self.current_amps  += amps
        self.current_power += power

    def is_overloaded(self) -> bool:
        '''
        判断是否过载：当前功率超出 [min_power, max_power] 区间
        '''
        e = 1e-4
        if self.current_power > self.max_power[self.current_step] + e \
           or self.current_power < self.min_power[self.current_step] - e:
            return True
        return False

    def get_how_overloaded(self) -> float:
        '''
        返回“过载幅度”的度量（kW 的绝对超限量）。
        注意：当前实现只与 max_power 比较（向上越界时有效），
        若向下越界（低于 min_power）则度量可能不准确（见下方注记）。
        '''
        if self.is_overloaded():
            return np.abs(self.current_power - self.max_power[self.current_step])
        else:
            return 0

    def __str__(self) -> str:
        '''人类可读的当前状态摘要'''
        return (f'  - Transformer {self.id}:  {self.min_power[self.current_step]:.1f} / '
                f'{self.current_power:5.1f} (L:{self.inflexible_load[self.current_step]:5.1f},'
                f' PV: {self.solar_power[self.current_step]:5.1f},'
                f' EVs: {(self.current_power - self.inflexible_load[self.current_step] - self.solar_power[self.current_step]):5.1f}) /'
                f'{self.max_power[self.current_step]:5.1f} kW'
                f'\t CSs: {self.cs_ids}')
