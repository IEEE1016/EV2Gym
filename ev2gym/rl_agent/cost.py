'''
此文件定义了 EV2Gym 的“代价/奖励”函数（用于安全/合规等指标）。
注意：这些函数不是 Gym 的 reward，更多是作为“额外度量”或安全目标。
'''
import math


def transformer_overload_usrpenalty_cost(env, total_costs, user_satisfaction_list, *args):
    """
    变压器过载 + 用户满意度惩罚 的代价函数。
    返回值越大表示越“糟糕”（代价更高）。
    组成：
      1) 变压器过载：对每个 transformer 的过载程度求和，并乘以 100
         - tr.get_how_overloaded() 建议返回 [0, +∞) 的无量纲比值（>0 表示过载）
      2) 用户满意度惩罚：对每个用户满意度分数 score（越大越好）叠加 exp 型惩罚
         - 惩罚项 = 100 * exp(-10 * score)，score 越小惩罚越大
    """
    cost = 0
    # 1) 变压器过载代价（线性放大）
    for tr in env.transformers:
        cost += 100 * tr.get_how_overloaded()

    # 2) 用户满意度代价（指数型，低分会被显著放大）
    for score in user_satisfaction_list:
        cost += 100 * math.exp(-10 * score)

    return cost


def ProfitMax_TrPenalty_UserIncentives_safety(env, total_costs, user_satisfaction_list, *args):
    """
    带安全项的“利润最大化”奖励（占位版本）：
    当前实现仅将 total_costs 原样作为 reward 返回。
    - 如果 total_costs 是“利润”（正值更好），那此函数就是“利润最大化”的奖励。
    - 若 total_costs 是“成本”（负号方向），需在外层统一约定符号（例如取负）。
    建议：在此处叠加安全项（如过载或满意度惩罚的负加权），构成综合目标。
    """
    reward = total_costs
    return reward
