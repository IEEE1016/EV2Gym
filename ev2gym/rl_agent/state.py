'''  该文件定义了多种供 RL 智能体使用的状态函数（state function） '''
import math
import numpy as np


def PublicPST(env, *args):
    '''
    PublicPST：公共功率指令（Public Power Setpoints）为核心的观测。
    返回一个向量（np.array），包含：
    - 归一化时间进度、当前时刻的公共功率指令、上一步实际用电功率、
    - 以及按变压器→充电站→端口遍历的 EV 信息（若无车则填零）。
    '''
    state = [
        (env.current_step / env.simulation_length),  # 归一化时间进度 [0,1)
        # 可选：周几 / 时间正余弦（当前注释掉）
        # env.sim_date.weekday() / 7,
        # math.sin(env.sim_date.hour/24*2*math.pi),
        # math.cos(env.sim_date.hour/24*2*math.pi),
    ]

    # 目标功率指令：当前步的 setpoint（若越界则补 0）
    if env.current_step < env.simulation_length:
        setpoint = env.power_setpoints[env.current_step]
    else:
        setpoint = np.zeros((1))

    state.append(setpoint)

    # 上一步系统聚合功率（注意索引 current_step-1；step=0 时应确保初始化为 0）
    state.append(env.current_power_usage[env.current_step - 1])

    # 遍历：变压器 -> 充电站 -> 端口上的 EV
    for tr in env.transformers:
        for cs in env.charging_stations:
            if cs.connected_transformer == tr.id:
                for EV in cs.evs_connected:
                    if EV is not None:
                        # 每个端口添加 3 维：是否满电(1/0.5)、该车累计交换能量、已停留时间步长
                        state.append([
                            1 if EV.get_soc() == 1 else 0.5,
                            EV.total_energy_exchanged,
                            (env.current_step - EV.time_of_arrival),
                        ])
                    else:
                        # 无车：3 维全零
                        state.append(np.zeros(3))

    # 拼接为 1D 向量
    state = np.array(np.hstack(state))
    np.set_printoptions(suppress=True)
    return state


def V2G_profit_max(env, *args):
    '''
    V2GProfitMax 场景的状态函数。
    主要包含：
    - 当前步（未归一化）、上一步实际功率、
    - 未来 20 步的充电电价（不足补零）、以及每个端口的 (SoC, 剩余停留时间)。
    '''
    state = [
        (env.current_step),  # 当前步（可按需归一化）
    ]

    state.append(env.current_power_usage[env.current_step - 1])

    # 未来 20 步充电电价（取绝对值，长度不足补零）
    charge_prices = abs(env.charge_prices[0, env.current_step: env.current_step + 20])
    if len(charge_prices) < 20:
        charge_prices = np.append(charge_prices, np.zeros(20 - len(charge_prices)))
    state.append(charge_prices)

    # 遍历端口：添加 (SoC, 剩余步数)
    for tr in env.transformers:
        for cs in env.charging_stations:
            if cs.connected_transformer == tr.id:
                for EV in cs.evs_connected:
                    if EV is not None:
                        state.append([
                            EV.get_soc(),
                            EV.time_of_departure - env.current_step,
                        ])
                    else:
                        state.append(np.zeros(2))

    state = np.array(np.hstack(state))
    return state


def V2G_profit_max_loads(env, *args):
    '''
    V2GProfitMax 场景（含负荷信息）的状态函数。
    在 V2G_profit_max 基础上，新增：
    - 每个变压器未来 20 步的 (不可调负荷-光伏) 以及功率上限约束。
    '''
    state = [
        (env.current_step),
    ]
    state.append(env.current_power_usage[env.current_step - 1])

    # 未来 20 步充电电价（不足补零）
    charge_prices = abs(env.charge_prices[0, env.current_step: env.current_step + 20])
    if len(charge_prices) < 20:
        charge_prices = np.append(charge_prices, np.zeros(20 - len(charge_prices)))
    state.append(charge_prices)

    # 变压器层面：负荷/光伏预测、功率上限；然后附加端口级 (SoC, 剩余步数)
    for tr in env.transformers:
        loads, pv = tr.get_load_pv_forecast(step=env.current_step, horizon=20)
        power_limits = tr.get_power_limits(step=env.current_step, horizon=20)
        state.append(loads - pv)      # 净负荷（负荷-光伏）
        state.append(power_limits)    # 功率上限曲线

        for cs in env.charging_stations:
            if cs.connected_transformer == tr.id:
                for EV in cs.evs_connected:
                    if EV is not None:
                        state.append([
                            EV.get_soc(),
                            EV.time_of_departure - env.current_step,
                        ])
                    else:
                        state.append(np.zeros(2))

    state = np.array(np.hstack(state))
    return state


def BusinessPSTwithMoreKnowledge(env, *args):
    '''
    Business 场景，提供更丰富的“可公开知识”：
    - 归一化时间进度、当前 setpoint 与可充功率潜力、
    - 每个变压器的最大电流（缩放）、
    - 每个端口的 (到达时刻、离开时刻、SoC) 等。
    注意：这里一些注释掉的特征可按需恢复。
    '''
    state = [
        (env.current_step) / env.simulation_length,  # 归一化时间进度
        # env.sim_date.weekday() / 5,
        # math.sin(env.sim_date.hour/12*2*math.pi),
        # math.cos(env.sim_date.hour/12*2*math.pi),
    ]

    # 当前 setpoint 与可充功率潜力（末步时回看上一时刻）
    if env.current_step < env.simulation_length:
        state.append(env.power_setpoints[env.current_step])
        state.append(env.charge_power_potential[env.current_step])
    else:
        state.append(env.power_setpoints[env.current_step - 1])
        state.append(env.charge_power_potential[env.current_step - 1])

    # 变压器最大电流（缩放），以及端口层面的到离站与 SoC
    for tr in env.transformers:
        state.append(tr.max_current / 100)  # 简单缩放，避免数值过大
        for cs in env.charging_stations:
            if cs.connected_transformer == tr.id:
                for EV in cs.evs_connected:
                    if EV is not None:
                        state.append([
                            EV.time_of_arrival / env.simulation_length,     # 到达时刻（归一化）
                            EV.etime_of_departure / env.simulation_length,  # 计划离开（归一化）
                            EV.get_soc(),                                    # SoC
                        ])
                    else:
                        state.append(np.zeros(3))

    state = np.array(np.hstack(state))
    np.set_printoptions(suppress=True)
    return state


def V2G_grid_state(env, *args):
    '''
    带电网量测/状态的观测：
    - 周几、小时正余弦（周期特征）
    - 未来 step_ahead 步的电价（默认 1 步）
    - 当前 setpoint、上一步实际功率
    - 上一时刻（或 0 步时用当下）的节点有功/无功
    - 每个端口的 (当前电量、剩余停留时间、所属母线)
    '''
    state = [
        env.sim_date.weekday() / 7,                           # 周几（0~6）归一化
        math.sin(env.sim_date.hour / 24 * 2 * math.pi),       # 小时正弦
        math.cos(env.sim_date.hour / 24 * 2 * math.pi),       # 小时余弦
    ]

    step_ahead = 1  # 价格前瞻步数（可调）

    # 未来价格片段（长度不足补零）
    charge_prices = env.charge_prices[0, env.current_step: env.current_step + step_ahead]
    if len(charge_prices) < step_ahead:
        charge_prices = np.append(charge_prices, np.zeros(step_ahead - len(charge_prices)))
    state.append(charge_prices)

    # 当前 setpoint（越界则设为 0）
    if env.current_step < env.simulation_length:
        setpoint = env.power_setpoints[env.current_step]
    else:
        setpoint = 0
    state.append(setpoint)

    # 上一步实际功率
    state.append(env.current_power_usage[env.current_step - 1])

    # 节点量测（t=0 用当前；否则用 t-1），去掉索引 0 的平衡节点，保留 [1:]
    step = env.current_step
    if step == 0:
        state.append(env.node_active_power[1:, step])
        state.append(env.node_reactive_power[1:, step])
    else:
        state.append(env.node_active_power[1:, step - 1])
        state.append(env.node_reactive_power[1:, step - 1])

    # 端口级 EV 特征：当前电量（绝对值）、剩余停留时间、所属母线（由充电站提供）
    for cs in env.charging_stations:
        for EV in cs.evs_connected:
            if EV is not None:
                state.append([
                    EV.current_capacity,
                    EV.time_of_departure - env.current_step + 1,
                    cs.connected_bus,
                ])
            else:
                state.append(np.zeros(3))

    state = np.array(np.hstack(state))
    return state
