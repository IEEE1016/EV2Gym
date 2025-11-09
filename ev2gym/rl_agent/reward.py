''' 
该文件给出多种 RL 奖励函数的示例。 
你也可以在此文件或自定义文件里，按相同签名新增自己的奖励函数。
'''
import math
import numpy as np


def SquaredTrackingErrorReward(env, *args):
    '''
    奖励 = - (目标功率与实际功率的“平方误差”)
    这里的“目标功率”取 min(公共功率指令, 可充功率潜力)，避免要求超过物理上限。
    注意：使用了 env.current_step-1（上一步的数据），保证在 step() 末尾计算。
    '''
    reward = - (min(env.power_setpoints[env.current_step-1], 
                    env.charge_power_potential[env.current_step-1]) 
                - env.current_power_usage[env.current_step-1]) ** 2
    return reward


def SqTrError_TrPenalty_UserIncentives(env, _, user_satisfaction_list, *args):
    '''
    在“平方跟踪误差”基础上加入两类惩罚：
    - 变压器过载惩罚（对每个 tr 叠加 100 * overload）
    - 用户满意度惩罚（对每个 score 叠加 1000 * (1-score)）
    额外还将目标功率与变压器功率上限做三者 min 限幅。
    '''
    tr_max_limit = env.transformers[0].max_power[env.current_step-1]

    reward = - (min(env.power_setpoints[env.current_step-1],
                    env.charge_power_potential[env.current_step-1],
                    tr_max_limit)
                - env.current_power_usage[env.current_step-1]) ** 2

    for tr in env.transformers:
        reward -= 100 * tr.get_how_overloaded()

    for score in user_satisfaction_list:
        reward -= 1000 * (1 - score)

    return reward


def ProfitMax_TrPenalty_UserIncentives(env, total_costs, user_satisfaction_list, *args):
    '''
    “利润最大化 + 安全/用户惩罚”：
    - 起点 reward = total_costs（如果 total_costs 表示利润→越大越好）
    - 叠加惩罚：变压器过载、用户满意度（指数型）
    '''
    reward = total_costs

    for tr in env.transformers:
        reward -= 100 * tr.get_how_overloaded()

    for score in user_satisfaction_list:
        reward -= 100 * math.exp(-10 * score)

    return reward


def SquaredTrackingErrorRewardWithPenalty(env, *args):
    '''
    平方误差为主，若“可充电潜力不为 0 但你却没充电”，额外 -100 罚分。
    '''
    if env.current_power_usage[env.current_step-1] == 0 and env.charge_power_potential[env.current_step-2] != 0:
        reward = - (min(env.power_setpoints[env.current_step-1],
                        env.charge_power_potential[env.current_step-1])
                    - env.current_power_usage[env.current_step-1]) ** 2 - 100
    else:
        reward = - (min(env.power_setpoints[env.current_step-1],
                        env.charge_power_potential[env.current_step-1])
                    - env.current_power_usage[env.current_step-1]) ** 2
    return reward


def SimpleReward(env, *args):
    '''
    只用“公共功率指令”做目标，不考虑“可充功率潜力”。
    '''
    reward = - (env.power_setpoints[env.current_step-1] 
                - env.current_power_usage[env.current_step-1]) ** 2
    return reward


def MinimizeTrackerSurplusWithChargeRewards(env, *args):
    '''
    目标：减少“超跟踪”（实际 > 目标）的平方惩罚，同时为“实际用电”给线性奖励。
    - 若实际功率超过设定点，罚 (实际-目标)^2
    - 同时加上 + 实际功率（鼓励充电）
    '''
    reward = 0
    if env.power_setpoints[env.current_step-1] < env.current_power_usage[env.current_step-1]:
        reward -= (env.current_power_usage[env.current_step-1]
                   - env.power_setpoints[env.current_step-1]) ** 2
    reward += env.current_power_usage[env.current_step-1]
    return reward


def profit_maximization(env, total_costs, user_satisfaction_list, *args):
    '''
    以“利润”为主目标，同时对用户满意度采用指数型惩罚（score 越低罚越多）。
    '''
    reward = total_costs
    for score in user_satisfaction_list:
        reward -= 100 * math.exp(-10 * score)
    return reward


def V2G_grid_full_reward(env, total_costs, user_satisfaction_list, *args):
    '''
    电网版综合奖励（利润 + 电压约束 + 用户满意度）：
    - 基线：利润 total_costs
    - 用户满意度：对“离开时未达目标”的 EV 加二次罚
    - 电压：对 |1 - V| 超过 0.05 的偏差以 1000 * loss_v 罚（按母线聚合）
    '''
    reward = total_costs
    verbose = False

    user_costs = 0
    for ev in env.departing_evs:
        if verbose:
            print(f'!!! EV: {ev.current_capacity} | {ev.desired_capacity}')
        user_costs += -(ev.current_capacity - ev.desired_capacity) ** 2

    current_step = env.current_step - 1
    v_m = env.node_voltage[:, current_step]
    loss_v = np.minimum(np.zeros_like(v_m), 0.05 - np.abs(1 - v_m)).sum()

    return reward + 1000 * loss_v + user_costs


def V2G_grid_simple_reward(env, total_costs, user_satisfaction_list, *args):
    '''
    只看电压：对电压越界(|1-V|>0.05)进行 1000 * loss_v 罚分。
    '''
    current_step = env.current_step - 1
    v_m = env.node_voltage[:, current_step]
    loss_v = np.minimum(np.zeros_like(v_m), 0.05 - np.abs(1 - v_m)).sum()
    return 1000 * loss_v


def V2G_profitmax(env, total_costs, user_satisfaction_list, *args):
    '''
    利润为主 + 对“离开时未达目标容量”的 EV 加线性罚（每 1kWh 差距罚 100）。
    '''
    reward = total_costs
    user_costs = 0
    for ev in env.departing_evs:
        if ev.desired_capacity > ev.current_capacity:
            user_costs += -100 * (ev.desired_capacity - ev.current_capacity)
    return reward + user_costs


def V2G_costs_simple(env, total_costs, user_satisfaction_list, *args):
    '''
    最简单的利润型奖励：直接返回 total_costs。
    '''
    reward = total_costs
    return reward


def V2G_profitmaxV2(env, total_costs, user_satisfaction_list, *args):
    '''
    利润 + 预估“将来达不到目标容量”的风险罚：
    - 对每个在站 EV，估计最早“充满所需步数” vs “剩余停留步数”，不足则罚
    - 已离站且未达目标的，再追加一个终态罚（线性或二次由 linear 控制）
    '''
    reward = total_costs
    verbose = False

    user_costs = 0
    linear = False
    cost_multiplier = 0.1 if linear else 0.05

    for cs in env.charging_stations:
        for ev in cs.evs_connected:
            if ev is not None:
                # “充满所需的最少步数”
                min_steps_to_full = (ev.desired_capacity - ev.current_capacity) / \
                    (ev.max_ac_charge_power / (60 / env.timescale))
                departing_step = ev.time_of_departure - env.current_step

                if min_steps_to_full > departing_step:
                    # 预测在剩余时间内的“最低可达容量”
                    min_capacity_at_time = ev.desired_capacity - ((departing_step + 1) * ev.max_ac_charge_power / (60 / env.timescale))
                    cost = (min_capacity_at_time - ev.current_capacity)
                    cost = cost_multiplier * (cost if linear else cost ** 2)
                    user_costs += -cost

    # 对刚离站但未达目标者追加罚分
    for ev in env.departing_evs:
        if ev.desired_capacity > ev.current_capacity:
            gap = ev.desired_capacity - ev.current_capacity
            user_costs += -(cost_multiplier * (gap if linear else gap ** 2))

    return reward + user_costs


def Grid_V2G_profitmaxV2(env, total_costs, user_satisfaction_list, *args):
    '''
    在 V2G_profitmaxV2 的基础上，额外加入电压约束罚：
    - 电压罚：50_000 * loss_v（对 |1-V|>0.05 的偏差聚合）
    '''
    reward = total_costs
    verbose = False

    user_costs = 0
    linear = False
    cost_multiplier = 0.1 if linear else 0.05

    # 站内 EV 的“无法按时充满”预测罚
    for cs in env.charging_stations:
        for ev in cs.evs_connected:
            if ev is not None:
                min_steps_to_full = (ev.desired_capacity - ev.current_capacity) / \
                    (ev.max_ac_charge_power / (60 / env.timescale))
                departing_step = ev.time_of_departure - env.current_step

                if min_steps_to_full > departing_step:
                    min_capacity_at_time = ev.desired_capacity - ((departing_step + 1) * ev.max_ac_charge_power / (60 / env.timescale))
                    cost = (min_capacity_at_time - ev.current_capacity)
                    cost = cost_multiplier * (cost if linear else cost ** 2)
                    user_costs += -cost

    # 刚离站但未达目标者的终态罚
    for ev in env.departing_evs:
        if ev.desired_capacity > ev.current_capacity:
            gap = ev.desired_capacity - ev.current_capacity
            user_costs += -(cost_multiplier * (gap if linear else gap ** 2))

    # 电压约束罚
    current_step = env.current_step - 1
    v_m = env.node_voltage[:, current_step]
    loss_v = np.minimum(np.zeros_like(v_m), 0.05 - np.abs(1 - v_m)).sum()

    return reward + user_costs + 50_000 * loss_v


def pst_V2G_profitmaxV2(env, total_costs, user_satisfaction_list, *args):
    '''
    利润 + 预估“无法按时充满”罚 + PST（公共功率指令）越上限惩罚：
    - 若实际功率大于 setpoint，则 pst_violation 为负值（惩罚）
    - 通过 1000 * pst_violation 加到奖励（相当于扣分）
    '''
    reward = total_costs
    verbose = False

    user_costs = 0
    linear = False
    cost_multiplier = 0.1 if linear else 0.05

    # 站内 EV 的“无法按时充满”预测罚
    for cs in env.charging_stations:
        for ev in cs.evs_connected:
            if ev is not None:
                min_steps_to_full = (ev.desired_capacity - ev.current_capacity) / \
                    (ev.max_ac_charge_power / (60 / env.timescale))
                departing_step = ev.time_of_departure - env.current_step

                if min_steps_to_full > departing_step:
                    min_capacity_at_time = ev.desired_capacity - ((departing_step + 1) * ev.max_ac_charge_power / (60 / env.timescale))
                    cost = (min_capacity_at_time - ev.current_capacity)
                    cost = cost_multiplier * (cost if linear else cost ** 2)
                    user_costs += -cost

    # 刚离站但未达目标者的终态罚
    for ev in env.departing_evs:
        if ev.desired_capacity > ev.current_capacity:
            gap = ev.desired_capacity - ev.current_capacity
            user_costs += -(cost_multiplier * (gap if linear else gap ** 2))

    # PST 越界惩罚（实际 > 设定点）
    pst_violation = 0
    if env.power_setpoints[env.current_step-1] < env.current_power_usage[env.current_step-1]:
        pst_violation += (env.power_setpoints[env.current_step-1] 
                          - env.current_power_usage[env.current_step-1])  # 负数

    return reward + user_costs + 1000 * pst_violation
