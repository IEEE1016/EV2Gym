'''
该文件用于加载 EV City 环境所需的数据与对象（车辆、充电桩、变压器、电价、负荷等）
'''

import numpy as np
import pandas as pd
import math
import datetime
import pkg_resources
import json
from typing import List, Tuple

from ev2gym.models.ev_charger import EV_Charger
from ev2gym.models.ev import EV
from ev2gym.models.transformer import Transformer
from ev2gym.models.grid import PowerGrid

from ev2gym.utilities.utils import EV_spawner, generate_power_setpoints, EV_spawner_GF


def load_ev_spawn_scenarios(env) -> None:
    '''加载仿真中 EV 的到达/停留/需求等“生成场景”参数'''
    # 加载不同车型规格（异构）
    if env.config['heterogeneous_ev_specs']:

        # 允许从配置指定 json 文件，否则用内置资源
        if "ev_specs_file" in env.config:
            ev_specs_file = env.config['ev_specs_file']
        else:
            ev_specs_file = pkg_resources.resource_filename(
                'ev2gym', 'data/ev_specs.json')

        with open(ev_specs_file) as f:
            env.ev_specs = json.load(f)

        # 统计并归一化各车型注册量，用于按比例采样
        registrations = np.zeros(len(env.ev_specs.keys()))
        for i, ev_name in enumerate(env.ev_specs.keys()):
            registrations[i] = env.ev_specs[ev_name]['number_of_registrations']
        env.normalized_ev_registrations = registrations/registrations.sum()

    # 特殊场景：GF（直接加载预处理好的 numpy 数据）
    if env.scenario == 'GF':
        env.df_arrival = np.load('./GF_data/time_of_arrival.npy')  # 工作日到达分布
        env.time_of_connection_vs_hour_weekday = np.load(
            './GF_data/weekday_time_of_stay.npy')
        env.time_of_connection_vs_hour_weekend = np.load(
            './GF_data/weekend_time_of_stay.npy')
        env.df_req_energy_weekday = np.load('./GF_data/weekday_volumeKWh.npy')
        env.df_req_energy_weekend = np.load('./GF_data/weekend_volumeKWh.npy')
        return

    # 常规场景：从包内资源文件读取分布数据
    df_arrival_week_file = pkg_resources.resource_filename(
        'ev2gym', 'data/distribution-of-arrival.csv')
    df_arrival_weekend_file = pkg_resources.resource_filename(
        'ev2gym', 'data/distribution-of-arrival-weekend.csv')
    df_connection_time_file = pkg_resources.resource_filename(
        'ev2gym', 'data/distribution-of-connection-time.csv')
    df_energy_demand_file = pkg_resources.resource_filename(
        'ev2gym', 'data/distribution-of-energy-demand.csv')
    time_of_connection_vs_hour_file = pkg_resources.resource_filename(
        'ev2gym', 'data/time_of_connection_vs_hour.npy')

    df_req_energy_file = pkg_resources.resource_filename(
        'ev2gym', 'data/mean-demand-per-arrival.csv')
    df_time_of_stay_vs_arrival_file = pkg_resources.resource_filename(
        'ev2gym', 'data/mean-session-length-per.csv')

    # 基础统计分布
    env.df_arrival_week = pd.read_csv(df_arrival_week_file)      # 工作日到达
    env.df_arrival_weekend = pd.read_csv(df_arrival_weekend_file)  # 周末到达
    env.df_connection_time = pd.read_csv(df_connection_time_file)   # 连接时长
    env.df_energy_demand = pd.read_csv(df_energy_demand_file)       # 能量需求
    env.time_of_connection_vs_hour = np.load(time_of_connection_vs_hour_file)  # 不同时段连接概率

    # 到达能量需求（按场景类型列：workplace/private/public）
    env.df_req_energy = pd.read_csv(df_req_energy_file).rename(
        columns={'work': 'workplace', 'home': 'private'}
    ).fillna(0)

    # 到达时间-停留时长关系
    env.df_time_of_stay_vs_arrival = pd.read_csv(
        df_time_of_stay_vs_arrival_file
    ).fillna(0).rename(columns={'work': 'workplace', 'home': 'private'})


def load_power_setpoints(env) -> np.ndarray:
    '''
    基于日前电价生成功率设定值（或从回放中读取；或关闭则为零）
    '''
    if env.load_from_replay_path:
        return env.replay.power_setpoints
    else:
        if not env.config['power_setpoint_enabled']:
            return np.zeros(env.simulation_length)
        else:
            return generate_power_setpoints(env)


def generate_residential_inflexible_loads(env) -> np.ndarray:
    '''
    生成每个变压器的“不可调负荷”（住宅负荷基线），按时标重采样并切片到仿真区间
    返回形状：(n_transformers, simulation_length)
    '''
    # 读取住宅负荷数据（列为不同样本户，行随时间）
    data_path = pkg_resources.resource_filename('ev2gym', 'data/residential_loads.csv')
    data = pd.read_csv(data_path, header=None)

    desired_timescale = env.timescale               # 期望仿真步长（分钟）
    simulation_length = env.simulation_length
    simulation_date = env.sim_starting_date.strftime('%Y-%m-%d %H:%M:%S')
    number_of_transformers = env.number_of_transformers

    dataset_timescale = 15                          # 数据原始步长 15 min
    dataset_starting_date = '2022-01-01 00:00:00'

    # 对齐时间分辨率：大于=聚合，小于=重复
    if desired_timescale > dataset_timescale:
        data = data.groupby(data.index // (desired_timescale/dataset_timescale)).max()
    elif desired_timescale < dataset_timescale:
        data = data.loc[data.index.repeat(dataset_timescale/desired_timescale)].reset_index(drop=True)

    # 拼接两年数据，方便跨年切片
    data = pd.concat([data, data], ignore_index=True)

    # 添加时间索引列
    data['date'] = pd.date_range(
        start=dataset_starting_date, periods=data.shape[0], freq=f'{desired_timescale}min')

    # 将仿真开始时间的年份替换为数据年份，用于对齐
    year = int(dataset_starting_date.split('-')[0])
    simulation_date = f'{year}-{simulation_date.split("-")[1]}-{simulation_date.split("-")[2]}'

    # 找到切片起点并截取仿真长度
    simulation_index = data[data['date'] == simulation_date].index[0]
    data = data[simulation_index:simulation_index+simulation_length]

    # 丢弃日期列
    data = data.drop(columns=['date'])
    new_data = pd.DataFrame()

    # 为每个变压器随机抽取10列样本相加，构造其不可调负荷
    for i in range(number_of_transformers):
        new_data['tr_'+str(i)] = data.sample(10, axis=1, random_state=env.tr_seed).sum(axis=1)

    return new_data.to_numpy().T  # (n_tr, T)


def generate_pv_generation(env) -> np.ndarray:
    '''
    生成每个变压器的光伏发电曲线：加载基准 → 平滑 → 复制扩展 → 切片 → 为每个变压器引入轻微随机扰动
    '''
    data_path = pkg_resources.resource_filename('ev2gym', 'data/pv_netherlands.csv')
    data = pd.read_csv(data_path, sep=',', header=0)
    data.drop(['time', 'local_time'], inplace=True, axis=1)

    desired_timescale = env.timescale
    simulation_length = env.simulation_length
    simulation_date = env.sim_starting_date.strftime('%Y-%m-%d %H:%M:%S')
    number_of_transformers = env.number_of_transformers

    dataset_timescale = 60
    dataset_starting_date = '2019-01-01 00:00:00'

    # 对齐时间分辨率
    if desired_timescale > dataset_timescale:
        data = data.groupby(data.index // (desired_timescale/dataset_timescale)).max()
    elif desired_timescale < dataset_timescale:
        data = data.loc[data.index.repeat(dataset_timescale/desired_timescale)].reset_index(drop=True)

    # 平滑处理（滚动均值 + 指数加权）
    data['electricity'] = data['electricity'].rolling(window=60//desired_timescale, min_periods=1).mean()
    data['electricity'] = data['electricity'].ewm(span=60//desired_timescale, adjust=True).mean()

    # 复制两年并加时间索引
    data = pd.concat([data, data], ignore_index=True)
    data['date'] = pd.date_range(start=dataset_starting_date, periods=data.shape[0], freq=f'{desired_timescale}min')

    # 对齐到仿真日期并切片
    year = int(dataset_starting_date.split('-')[0])
    simulation_date = f'{year}-{simulation_date.split("-")[1]}-{simulation_date.split("-")[2]}'
    simulation_index = data[data['date'] == simulation_date].index[0]
    data = data[simulation_index:simulation_index+simulation_length]

    data = data.drop(columns=['date'])
    new_data = pd.DataFrame()

    # 为每个变压器加入 0.9~1.1 的随机缩放
    for i in range(number_of_transformers):
        new_data['tr_'+str(i)] = data * env.tr_rng.uniform(0.9, 1.1)

    return new_data.to_numpy().T


def load_transformers(env) -> List[Transformer]:
    '''
    加载变压器对象列表：
    - 若从回放读取，则直接返回
    - 否则按拓扑或平均分配方式生成，并附加不可调负荷和光伏
    '''
    if env.load_from_replay_path is not None:
        return env.replay.transformers

    transformers = []

    # 是否包含不可调负荷
    if env.config['inflexible_loads']['include']:
        if env.scenario == 'private':
            inflexible_loads = generate_residential_inflexible_loads(env)
        else:
            # TODO: 不同场景的不可调负荷可单独定义
            inflexible_loads = generate_residential_inflexible_loads(env)
    else:
        inflexible_loads = np.zeros((env.number_of_transformers, env.simulation_length))

    # 是否包含光伏
    if env.config['solar_power']['include']:
        solar_power = generate_pv_generation(env)
    else:
        solar_power = np.zeros((env.number_of_transformers, env.simulation_length))

    if env.charging_network_topology:
        # 按拓扑文件构建：每个变压器挂多个充电站
        cs_counter = 0
        for i, tr in enumerate(env.charging_network_topology):
            cs_ids = []
            for cs in env.charging_network_topology[tr]['charging_stations']:
                cs_ids.append(cs_counter)
                cs_counter += 1
            transformer = Transformer(
                id=i,
                env=env,
                cs_ids=cs_ids,
                max_power=env.charging_network_topology[tr]['max_power'],
                inflexible_load=inflexible_loads[i, :],
                solar_power=solar_power[i, :],
                simulation_length=env.simulation_length
            )
            transformers.append(transformer)
    else:
        # 无拓扑文件：根据 cs_transformers 平均分配
        for i in range(env.number_of_transformers):
            transformer = Transformer(
                id=i,
                env=env,
                cs_ids=np.where(np.array(env.cs_transformers) == i)[0],
                max_power=env.config['transformer']['max_power'],
                inflexible_load=inflexible_loads[i, :],
                solar_power=solar_power[i, :],
                simulation_length=env.simulation_length
            )
            transformers.append(transformer)

    env.n_transformers = len(transformers)
    return transformers


def load_ev_charger_profiles(env) -> List[EV_Charger]:
    '''
    加载充电桩对象列表：
    - 回放优先
    - 有拓扑按拓扑生成；否则按配置批量生成
    '''
    charging_stations = []
    if env.load_from_replay_path is not None:
        return env.replay.charging_stations

    v2g_enabled = env.config['v2g_enabled']

    if env.charging_network_topology:
        # 从拓扑逐个构建充电站
        cs_counter = 0
        for i, tr in enumerate(env.charging_network_topology):
            for cs in env.charging_network_topology[tr]['charging_stations']:
                ev_charger = EV_Charger(
                    id=cs_counter,
                    connected_bus=i,
                    connected_transformer=i,
                    min_charge_current=env.charging_network_topology[tr]['charging_stations'][cs]['min_charge_current'],
                    max_charge_current=env.charging_network_topology[tr]['charging_stations'][cs]['max_charge_current'],
                    min_discharge_current=env.charging_network_topology[tr]['charging_stations'][cs]['min_discharge_current'],
                    max_discharge_current=env.charging_network_topology[tr]['charging_stations'][cs]['max_discharge_current'],
                    voltage=env.charging_network_topology[tr]['charging_stations'][cs]['voltage'],
                    n_ports=env.charging_network_topology[tr]['charging_stations'][cs]['n_ports'],
                    charger_type=env.charging_network_topology[tr]['charging_stations'][cs]['charger_type'],
                    phases=env.charging_network_topology[tr]['charging_stations'][cs]['phases'],
                    timescale=env.timescale,
                    verbose=env.verbose,
                )
                cs_counter += 1
                charging_stations.append(ev_charger)
        env.cs = len(charging_stations)
        return charging_stations
    else:
        # 无拓扑：按配置批量创建
        if v2g_enabled:
            max_discharge_current = env.config['charging_station']['max_discharge_current']
            min_discharge_current = env.config['charging_station']['min_discharge_current']
        else:
            max_discharge_current = 0
            min_discharge_current = 0

        for i in range(env.cs):
            ev_charger = EV_Charger(
                id=i,
                connected_bus=env.cs_transformers[i],
                connected_transformer=env.cs_transformers[i],
                n_ports=env.number_of_ports_per_cs,
                max_charge_current=env.config['charging_station']['max_charge_current'],
                min_charge_current=env.config['charging_station']['min_charge_current'],
                max_discharge_current=max_discharge_current,
                min_discharge_current=min_discharge_current,
                phases=env.config['charging_station']['phases'],
                voltage=env.config['charging_station']['voltage'],
                timescale=env.timescale,
                verbose=env.verbose,
            )
            charging_stations.append(ev_charger)
        return charging_stations


def load_ev_profiles(env) -> List[EV]:
    '''
    加载/生成 EV 车辆到达与会话配置：
    - GF 场景调用 EV_spawner_GF
    - 其他场景调用 EV_spawner
    - 若生成结果为空则重试（保证至少有车辆）
    '''
    if env.load_from_replay_path is None:
        if env.scenario == 'GF':
            ev_profiles = EV_spawner_GF(env)
            while len(ev_profiles) == 0:
                ev_profiles = EV_spawner_GF(env)
            return ev_profiles

        ev_profiles = EV_spawner(env)
        while len(ev_profiles) == 0:
            ev_profiles = EV_spawner(env)
        return ev_profiles
    else:
        return env.replay.EVs


def load_electricity_prices(env) -> Tuple[np.ndarray, np.ndarray]:
    '''
    加载电价（€/kWh）：
    - 从回放读取或从历史 CSV（€/MWhe）读取并转换为 €/kWh
    - 充电价为负（成本），放电价为正（收益）
    - 放电价可乘以 config['discharge_price_factor']
    返回：(charge_prices, discharge_prices)，尺寸均为 (cs, T)
    '''
    if env.load_from_replay_path is not None:
        return env.replay.charge_prices, env.replay.discharge_prices

    if env.price_data is None:
        file_path = pkg_resources.resource_filename('ev2gym', 'data/Netherlands_day-ahead-2015-2024.csv')
        env.price_data = pd.read_csv(file_path, sep=',', header=0)

        # 清理与派生时间列
        drop_columns = ['Country', 'Datetime (Local)']
        env.price_data.drop(drop_columns, inplace=True, axis=1)
        env.price_data['year'] = pd.DatetimeIndex(env.price_data['Datetime (UTC)']).year
        env.price_data['month'] = pd.DatetimeIndex(env.price_data['Datetime (UTC)']).month
        env.price_data['day'] = pd.DatetimeIndex(env.price_data['Datetime (UTC)']).day
        env.price_data['hour'] = pd.DatetimeIndex(env.price_data['Datetime (UTC)']).hour

    data = env.price_data
    charge_prices = np.zeros((env.cs, env.simulation_length))
    discharge_prices = np.zeros((env.cs, env.simulation_length))

    # 逐步匹配时刻（按小时）取价，并做单位换算 €/MWhe → €/kWh（/1000）
    sim_temp_date = env.sim_date
    for i in range(env.simulation_length):
        year, month, day, hour = sim_temp_date.year, sim_temp_date.month, sim_temp_date.day, sim_temp_date.hour
        try:
            # 充电价取负号，放电价为正
            charge_prices[:, i] = -data.loc[
                (data['year'] == year) & (data['month'] == month) & (data['day'] == day) & (data['hour'] == hour),
                'Price (EUR/MWhe)'
            ].iloc[0] / 1000
            discharge_prices[:, i] = data.loc[
                (data['year'] == year) & (data['month'] == month) & (data['day'] == day) & (data['hour'] == hour),
                'Price (EUR/MWhe)'
            ].iloc[0] / 1000
        except:
            # 数据缺失兜底：改用 2022 年相同月日小时（若日>28 则减 1）
            print('Error: no price found for the given date and hour. Using 2022 prices instead.')
            year = 2022
            if day > 28:
                day -= 1
            charge_prices[:, i] = -data.loc[
                (data['year'] == year) & (data['month'] == month) & (data['day'] == day) & (data['hour'] == hour),
                'Price (EUR/MWhe)'
            ].iloc[0] / 1000
            discharge_prices[:, i] = data.loc[
                (data['year'] == year) & (data['month'] == month) & (data['day'] == day) & (data['hour'] == hour),
                'Price (EUR/MWhe)'
            ].iloc[0] / 1000

        # 时间前进一步（按 timescale）
        sim_temp_date = sim_temp_date + datetime.timedelta(minutes=env.timescale)

    # 放电价调整因子
    discharge_prices = discharge_prices * env.config['discharge_price_factor']
    return charge_prices, discharge_prices


def load_grid(env):
    '''
    加载电网对象：
    - 若从回放读取则复原
    - 若需要仿真电网，构建 PowerGrid，并生成 cs → transformer 的映射
    - 若不仿真电网且无拓扑，采用均匀分配方式生成映射
    '''
    if env.load_from_replay_path is not None:
        env.cs_transformers = env.replay.cs_transformers
        return env.replay.grid

    # 仿真电网
    if env.simulate_grid:
        if env.load_from_replay_path is None:
            pv_profile = load_pv_profiles(env)
        grid = PowerGrid(env.config, env=env, pv_profile=pv_profile)

        # 设置变压器数量与 cs → transformer 映射（均匀分配）
        env.number_of_transformers = grid.node_num - 1
        env.cs_transformers = [*np.arange(env.number_of_transformers)] * (env.cs // env.number_of_transformers)
        env.cs_transformers += np.arange(env.cs % env.number_of_transformers).tolist()

        assert env.charging_network_topology is None, "Charging network topology is not supported with grid simulation."
        return grid

    # 不仿真电网时，若无拓扑文件，则同样进行均匀分配
    if env.charging_network_topology is None:
        env.cs_transformers = [*np.arange(env.number_of_transformers)] * (env.cs // env.number_of_transformers)
        env.cs_transformers += np.arange(env.cs % env.number_of_transformers).tolist()

    return None


def load_pv_profiles(env) -> np.ndarray:
    '''
    加载并按时间分辨率处理的光伏基准数据（不做切片，返回含日期的一整段 DataFrame）
    用于 PowerGrid 仿真
    '''
    data_path = pkg_resources.resource_filename('ev2gym', 'data/pv_netherlands.csv')
    data = pd.read_csv(data_path, sep=',', header=0)
    data.drop(['time', 'local_time'], inplace=True, axis=1)

    desired_timescale = env.timescale
    dataset_timescale = 60
    dataset_starting_date = '2019-01-01 00:00:00'

    # 对齐时间分辨率
    if desired_timescale > dataset_timescale:
        data = data.groupby(data.index // (desired_timescale/dataset_timescale)).max()
    elif desired_timescale < dataset_timescale:
        data = data.loc[data.index.repeat(dataset_timescale/desired_timescale)].reset_index(drop=True)

    # 平滑
    data['electricity'] = data['electricity'].rolling(window=60//desired_timescale, min_periods=1).mean()
    data['electricity'] = data['electricity'].ewm(span=60//desired_timescale, adjust=True).mean()

    # 复制两年并添加时间索引
    data = pd.concat([data, data], ignore_index=True)
    data['date'] = pd.date_range(start=dataset_starting_date, periods=data.shape[0], freq=f'{desired_timescale}min')

    return data
