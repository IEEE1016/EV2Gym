"""
此脚本用于评估 ev2gym 环境的性能（可选择不同基线/控制器，生成回放并可用优化器求“最优”对比）。
"""
from ev2gym.models.ev2gym_env import EV2Gym  # Gym 环境主类
# 基于 Gurobi 的两类优化器（分别最小化功率跟踪误差、利润最大化）
from ev2gym.baselines.gurobi_models.tracking_error import PowerTrackingErrorrMin
from ev2gym.baselines.gurobi_models.profit_max import V2GProfitMaxOracleGB
# MPC 控制器（OCMF 与 eMPC 两套，分别支持 V2G/G2V）
from ev2gym.baselines.mpc.ocmf_mpc import OCMF_V2G, OCMF_G2V
from ev2gym.baselines.mpc.eMPC_v2 import eMPC_V2G_v2, eMPC_G2V_v2

# 动作封装：二元/三档/动作重缩放与可行化修复
from ev2gym.rl_agent.action_wrappers import BinaryAction, ThreeStep_Action, Rescale_RepairLayer

# 另一种利润最大化的 MPC/Oracle 实现
from ev2gym.baselines.mpc.V2GProfitMax import V2GProfitMaxOracle

# 启发式与随机智能体
from ev2gym.baselines.heuristics import RoundRobin, ChargeAsLateAsPossible, ChargeAsFastAsPossible
from ev2gym.baselines.heuristics import ChargeAsFastAsPossibleToDesiredCapacity, RandomAgent

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym


def eval():
    """
    跑一轮环境评估（可选择不同 agent），可保存回放和绘图。
    """
    save_plots = True  # 是否在仿真过程中保存图（由 env 内部实现）

    # 可选：从历史回放复现同一场景（用于“同样场景，换不同算法重跑”）
    replay_path = "./replay/replay_sim_2024_07_05_106720.pkl"
    replay_path = None  # 默认关闭回放复现

    # 选择仿真配置（不同 YAML = 不同场景/目标/电价/网络）
    config_file = "ev2gym/example_config_files/PublicPST.yaml"
    config_file = "ev2gym/example_config_files/V2GProfitMax.yaml"
    config_file = "ev2gym/example_config_files/V2GProfitPlusLoads.yaml"
    config_file = "ev2gym/example_config_files/V2Ggrid.yaml"  # 最终生效的是这一行

    # 创建环境：可选加载回放、是否保存回放/图像、是否打印详细日志
    env = EV2Gym(
        config_file=config_file,
        load_from_replay_path=replay_path,
        verbose=False,
        save_replay=True,
        save_plots=save_plots,
    )

    # 新回放文件的输出路径（基于 env 的仿真名自动生成）
    new_replay_path = f"replay/replay_{env.sim_name}.pkl"

    # 环境复位，拿到初始观测（state）与 info（此处未用）
    state, _ = env.reset()

    # 这里任选一个 agent（把对应行取消注释即可）：
    # agent = OCMF_V2G(env, control_horizon=30, verbose=True)
    # agent = OCMF_G2V(env, control_horizon=25, verbose=True)
    # agent = eMPC_V2G(env, control_horizon=15, verbose=False)
    # agent = V2GProfitMaxOracle(env, verbose=True)
    # agent = PowerTrackingErrorrMin(new_replay_path)
    # agent = eMPC_G2V(env, control_horizon=15, verbose=False)
    # agent = eMPC_V2G_v2(env, control_horizon=10, verbose=False)
    # agent = RoundRobin(env, verbose=False)
    # agent = ChargeAsLateAsPossible(verbose=False)
    # agent = ChargeAsFastAsPossible()
    agent = RandomAgent(verbose=False)  # 当前使用随机策略
    # agent = ChargeAsFastAsPossibleToDesiredCapacity()

    rewards = []  # 记录每步奖励

    # 主仿真循环：长度由配置中的 simulation_length 决定
    for t in range(env.simulation_length):
        actions = agent.get_action(env)  # 基线/控制器根据当前 env 决策动作（维度=端口总数）

        # 交给环境推进一步：返回新观测、即时奖励、终止/截断标记、统计信息
        new_state, reward, done, truncated, stats = env.step(actions)
        rewards.append(reward)

        # 提前结束：达到终止条件（如步数用尽、不可行、无 EV 等）
        if done:
            print(stats)  # 打印最后一步的汇总统计（利润、误差、过载等）
            print(f'End of simulation at step {env.current_step}')
            break

    return  # 提前返回：若想继续跑“最优求解对比”，可注释掉这一行

    # --------------------- 以下是“回放 + 优化器求最优”的示例流程 ---------------------

    # 1) 用跟踪误差最小化优化器在“同一回放场景”上求解（也可换成利润最大化）
    agent = PowerTrackingErrorrMin(replay_path=new_replay_path)
    # 或者使用利润最大化版本（需 Gurobi 许可）：
    # agent = V2GProfitMaxOracleGB(replay_path=new_replay_path)

    # 2) 重新创建环境，但这次从刚才保存的回放加载，以确保场景完全一致
    env = EV2Gym(
        config_file=config_file,
        load_from_replay_path=new_replay_path,  # 固定随机性和到离站等
        verbose=False,
        save_plots=True,
    )
    state, _ = env.reset()
    rewards_opt = []

    # 3) 在同一轨迹条件下，用优化器给出的“最优动作”再次推进，收集最优奖励
    for t in range(env.simulation_length):
        actions = agent.get_action(env)  # 优化器基于回放/当前状态给出决策
        new_state, reward, done, truncated, stats = env.step(actions, visualize=False)
        rewards_opt.append(reward)

        if done:
            print(stats)
            break


if __name__ == "__main__":
    # 可按需反复评估（目前只调用一次）
    # while True:
    eval()
