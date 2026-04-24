import numpy as np
import copy
from scipy.optimize import minimize # 用于p, b的数值优化
import matplotlib.pyplot as plt # 用于结果可视化

# =============================================================================
# 1. 常量与参数定义
# 确保这些参数与你论文第一章以及数学推导中的定义完全一致
# =============================================================================
class SystemParams:
    def __init__(self):
        # 博弈参数
        self.num_users = 10  # N
        self.num_servers = 5 # M

        # 用户成本权重
        self.omega_L = 0.3 # omega_l^L
        self.omega_T = 0.4 # omega_l^T
        self.omega_E = 0.3 # omega_l^E

        # 模型和数据参数 (来自第一章)
        self.e1 = 100 # Cycles/bit for FL training (e_1)
        self.omega_f1 = 0.5 # Weight for model size in FL training cycles (omega_f1)
        self.omega_f2 = 0.5 # Weight for data size in FL training cycles (omega_f2)
        self.d_model = 10 * 1024 * 1024 # Model size in bits (d_model)
        self.d0 = 10 * 1024 * 1024 # Data sample size in bits (d_0)
        self.D1 = 100 # Number of data samples (D_1)
        self.W_b = 1024 * 1024 # Bandwidth unit (W_b, 1 MHz)
        self.k1 = 1e-30 # Effective capacitance coefficient (k_1), tuned to avoid x collapsing at lower bound

        # 硬件和信道参数
        self.P_max = 0.1 # User max transmit power (P_max, 0.1W)
        self.noise_power = 1e-9 # Noise power (delta^2, -90 dBm)

        # 服务器总能力 (需要为每个服务器定义)
        self.F_total_servers = np.array([10e9, 12e9, 8e9, 11e9, 9e9]) # Total CPU frequency (F_m_total, in Hz) for each server
        self.B_total_servers = np.array([20e6, 25e6, 18e6, 22e6, 19e6]) # Total bandwidth (B_m_total, in Hz) for each server

        # 信道增益 (N x M 矩阵) - 假设随机生成，实际应根据场景设定
        self.channel_gain = np.random.rand(self.num_users, self.num_servers) * 1e-4 + 1e-5

        # 算法参数
        self.max_iterations = 200 # K_max
        self.epsilon_s = 1e-4 # Strategy convergence threshold (epsilon_s)
        self.epsilon_lambda = 1e-8 # Lambda convergence threshold (epsilon_lambda)
        # 口径B下 lambda 对实际频率(Hz)计价；更新量用“频率违约量(Hz)”
        self.gamma = 5e-16 # Shadow price update step size (gamma)
        self.min_input_val = 1e-6 # Minimum value for f, b, x to prevent division by zero or log(0)
        self.min_x_val = 0.01 # Minimum x_n value
        self.max_x_val = 0.99 # Maximum x_n value
        # 最佳响应内层交替优化次数与切换阈值（用于减小服务器来回震荡）
        self.inner_br_iterations = 3
        self.server_switch_margin = 1e-2

# =============================================================================
# 2. 辅助函数
# =============================================================================

class UserStrategy:
    """封装单个用户的策略"""
    def __init__(self, num_servers):
        self.a_m = np.zeros(num_servers, dtype=int) # 选择的服务器 One-hot
        self.x = 0.0 # 模型压缩比例
        self.f_m = np.zeros(num_servers) # 分配的计算资源比率
        self.p = 0.0 # 传输功率比率
        self.b_m = np.zeros(num_servers) # 分配的带宽比率

    def get_selected_server_idx(self):
        """返回用户选择的服务器索引，如果没有选择则返回-1"""
        selected_idx = np.where(self.a_m == 1)[0]
        return selected_idx[0] if len(selected_idx) > 0 else -1
    
    def to_array(self):
        """将策略转换为一维数组用于收敛检查"""
        # 注意：这里需要确保顺序和长度固定，用于计算范数
        # a_m (M), x (1), f_m (M), p (1), b_m (M)
        return np.concatenate((self.a_m.flatten(), [self.x], self.f_m.flatten(), [self.p], self.b_m.flatten()))

def calculate_local_load(x_n, params):
    """计算本地计算负载 L(x_n)"""
    return 25.2 * x_n**2 - 43.1 * x_n + 31.9

def calculate_T_comp(x_n, f_n_m_star, F_total_m_star, params):
    """计算计算时延 T_n^comp"""
    numerator = params.e1 * (params.omega_f1 * x_n * params.d_model * params.D1 + params.omega_f2 * params.d0 * params.D1)
    denominator = f_n_m_star * F_total_m_star
    return numerator / denominator if denominator > 0 else float('inf')

def calculate_T_comm(p_n, b_n_m_star, B_total_m_star, g_n_m_star, params):
    """计算通信时延 T_n^comm"""
    if b_n_m_star <= params.min_input_val or p_n <= params.min_input_val:
        return float('inf')
    
    channel_capacity_denom = params.noise_power * b_n_m_star * B_total_m_star
    if channel_capacity_denom <= 0: return float('inf') # Prevent division by zero if b_nm is too small

    sinr = (p_n * params.P_max * g_n_m_star) / channel_capacity_denom
    log_term = np.log2(1 + sinr)
    
    if log_term <= params.min_input_val: return float('inf') # Prevent log term being zero or negative

    return (params.W_b * params.D1) / (b_n_m_star * B_total_m_star * log_term)

def calculate_E_comm(p_n, b_n_m_star, B_total_m_star, g_n_m_star, params):
    """计算通信能耗 E_n^comm"""
    if b_n_m_star <= params.min_input_val or p_n <= params.min_input_val:
        return float('inf')
    
    channel_capacity_denom = params.noise_power * b_n_m_star * B_total_m_star
    if channel_capacity_denom <= 0: return float('inf')

    sinr = (p_n * params.P_max * g_n_m_star) / channel_capacity_denom
    log_term = np.log2(1 + sinr)

    if log_term <= params.min_input_val: return float('inf')

    return (p_n * params.P_max * params.W_b * params.D1) / (b_n_m_star * B_total_m_star * log_term)

def calculate_E_comp(x_n, f_n_m_star, F_total_m_star, params):
    """计算计算能耗 E_n^comp"""
    if f_n_m_star <= params.min_input_val:
        return float('inf')
    
    return params.e1 * (params.omega_f1 * x_n * params.d_model * params.D1 + params.omega_f2 * params.d0 * params.D1) * params.k1 * (f_n_m_star * F_total_m_star)**2

def calculate_cost_Jn(user_strategy, server_idx, user_idx, params):
    """
    计算用户 n 的固有成本 J_n
    user_strategy: UserStrategy object for user n
    server_idx: Index of the server chosen by user n
    user_idx: Index of the user (needed for channel gain)
    params: SystemParams object
    """
    if server_idx == -1: # No server chosen, assume high cost
        return float('inf')

    x_n = user_strategy.x
    f_n_m_star = user_strategy.f_m[server_idx]
    p_n = user_strategy.p
    b_n_m_star = user_strategy.b_m[server_idx]

    F_total_m_star = params.F_total_servers[server_idx]
    B_total_m_star = params.B_total_servers[server_idx]
    g_n_m_star = params.channel_gain[user_idx, server_idx] 

    L_n = calculate_local_load(x_n, params)
    T_n_comp = calculate_T_comp(x_n, f_n_m_star, F_total_m_star, params)
    T_n_comm = calculate_T_comm(p_n, b_n_m_star, B_total_m_star, g_n_m_star, params)
    E_n_comp = calculate_E_comp(x_n, f_n_m_star, F_total_m_star, params)
    E_n_comm = calculate_E_comm(p_n, b_n_m_star, B_total_m_star, g_n_m_star, params)

    T_n = T_n_comp + T_n_comm
    E_n = E_n_comm + E_n_comp

    cost_Jn = params.omega_L * L_n + params.omega_T * T_n + params.omega_E * E_n
    return cost_Jn

def calculate_extended_cost_Ln(user_strategy, server_idx, user_idx, lambda_m_star, params):
    """
    计算用户 n 的扩展成本 L_n
    user_strategy: UserStrategy object for user n
    server_idx: Index of the server chosen by user n
    user_idx: Index of the user (needed for J_n calculation)
    lambda_m_star: Shadow price of the chosen server (cost per Hz)
    params: SystemParams object
    """
    if server_idx == -1:
        return float('inf')
    
    J_n_cost = calculate_cost_Jn(user_strategy, server_idx, user_idx, params)
    
    if J_n_cost == float('inf'): return float('inf') 

    f_n_m_star = user_strategy.f_m[server_idx]
    
    F_total_m_star = params.F_total_servers[server_idx]

    # 口径B：资源费用=影子价格(每Hz) * 实际占用频率(f_n,m * F_m_total)
    shadow_price_term = lambda_m_star * f_n_m_star * F_total_m_star
    
    return J_n_cost + shadow_price_term

def solve_f_star_analytical(x_n, p_n, b_n_m_star, lambda_m_star, F_total_m_star, server_idx_for_f, user_idx_for_channel, f_upper_bound, params):
    """
    【核心实现】
    根据扩展成本函数 L_n，推导并求解 f_{n,m}^* 的解析解。
    这里为了代码的运行，我将使用一个内部数值优化来寻找 f。
    """
    def f_objective(f_val):
        # scipy 传入的是 shape=(1,) 数组，先转标量可避免 numpy 的未来兼容告警
        f_scalar = float(np.asarray(f_val).reshape(-1)[0])
        f_val_clipped = float(np.clip(f_scalar, params.min_input_val, f_upper_bound))
        
        temp_s = UserStrategy(params.num_servers)
        temp_s.x = x_n
        temp_s.p = p_n
        temp_s.b_m[server_idx_for_f] = b_n_m_star 
        temp_s.f_m[server_idx_for_f] = f_val_clipped

        # 传递正确的服务器索引 server_idx_for_f 给 calculate_extended_cost_Ln
        return calculate_extended_cost_Ln(temp_s, server_idx_for_f, user_idx_for_channel, lambda_m_star, params)
        
    initial_f_guess = 0.5
    bounds = [(params.min_input_val, f_upper_bound)]
    
    res = minimize(f_objective, initial_f_guess, bounds=bounds, method='L-BFGS-B')
    
    if not res.success or not np.isfinite(res.fun):
        # 稳健回退：一维网格扫描，避免优化器失败时长期卡在固定值
        candidates = np.linspace(0.05, 1.0, 20)
        best_f = initial_f_guess
        best_val = float("inf")
        for c in candidates:
            v = f_objective(c)
            if np.isfinite(v) and v < best_val:
                best_val = v
                best_f = c
        return np.clip(best_f, params.min_input_val, f_upper_bound)
    
    return np.clip(res.x[0], params.min_input_val, f_upper_bound)


def objective_pb_for_minimize(pb_vars, x_n, f_n_m_star, lambda_m_star, F_total_m_star, B_total_m_star, g_n_m_star, user_idx, params):
    """
    用于 scipy.optimize.minimize 的目标函数，优化 p_n 和 b_n_m_star
    pb_vars = [p_n, b_n_m_star]
    """
    p_n, b_n_m_star = pb_vars
    
    p_n = np.clip(p_n, params.min_input_val, 1.0)
    b_n_m_star = np.clip(b_n_m_star, params.min_input_val, 1.0)

    cost_comm_part = params.omega_T * calculate_T_comm(p_n, b_n_m_star, B_total_m_star, g_n_m_star, params) + \
                     params.omega_E * calculate_E_comm(p_n, b_n_m_star, B_total_m_star, g_n_m_star, params)
    
    return cost_comm_part


def optimize_pb_numerical(x_n, f_n_m_star, m_n_star_idx, lambda_m_star, user_idx, params):
    """
    【核心实现】
    数值优化 p_n 和 b_{n,m_n^*}
    这是一个内嵌优化，假定 x_n 和 f_{n,m_n^*} 是固定的。
    使用 scipy.optimize.minimize
    """
    initial_guess = [0.5, 0.5] # [p_n, b_n_m_star]
    bounds = [(params.min_input_val, 1.0), (params.min_input_val, 1.0)]

    args = (x_n, f_n_m_star, lambda_m_star, params.F_total_servers[m_n_star_idx], 
            params.B_total_servers[m_n_star_idx], params.channel_gain[user_idx, m_n_star_idx], 
            user_idx, params) 

    res = minimize(objective_pb_for_minimize, initial_guess, args=args, bounds=bounds, method='L-BFGS-B')
    
    if not res.success:
        return initial_guess[0], initial_guess[1]
    
    return res.x[0], res.x[1]


def solve_x_star_analytical(f_n_m_star, p_n, b_n_m_star, m_n_star_idx, lambda_m_star, user_idx, params):
    """
    【核心实现】
    根据扩展成本函数 L_n，推导并求解 x_n^* 的解析解。
    这是一个内嵌优化，假定 f_{n,m_n^*}, p_n, b_{n,m_n^*} 是固定的。
    你需要对 L_n 求 x_n 的偏导并令其为零。
    """
    C_L2 = params.omega_L * 25.2
    C_L1 = params.omega_L * (-43.1)

    T_comp_x_coeff = params.omega_T * params.e1 * params.omega_f1 * params.d_model * params.D1 / \
                     (f_n_m_star * params.F_total_servers[m_n_star_idx])

    E_comp_x_coeff = params.omega_E * params.e1 * params.omega_f1 * params.d_model * params.D1 * params.k1 * \
                     (f_n_m_star * params.F_total_servers[m_n_star_idx])**2

    numerator = -(C_L1 + T_comp_x_coeff + E_comp_x_coeff)
    denominator = 2 * C_L2

    if denominator == 0: 
        return np.random.uniform(params.min_x_val, params.max_x_val) # Fallback

    x_n_star = numerator / denominator
    
    return np.clip(x_n_star, params.min_x_val, params.max_x_val)

# =============================================================================
# 3. IBR 主循环
# =============================================================================
def solve_nash_equilibrium_shadow_price(params):
    """
    使用影子价格迭代最佳响应算法求解纳什均衡。
    """
    # 初始化用户策略
    current_strategies = [UserStrategy(params.num_servers) for _ in range(params.num_users)]
    for n in range(params.num_users):
        # 随机初始化所有策略变量
        chosen_server_idx = np.random.randint(0, params.num_servers)
        current_strategies[n].a_m[chosen_server_idx] = 1
        current_strategies[n].x = np.random.uniform(params.min_x_val, params.max_x_val)
        current_strategies[n].f_m[chosen_server_idx] = np.random.uniform(params.min_input_val, 1.0)
        current_strategies[n].p = np.random.uniform(params.min_input_val, 1.0)
        current_strategies[n].b_m[chosen_server_idx] = np.random.uniform(params.min_input_val, 1.0)
        
    # 初始化影子价格
    # 口径B下 lambda 的单位为 Cost/Hz，给一个可驱动价格反馈的初值
    current_lambdas = np.full(params.num_servers, 5e-7) # 初始影子价格

    # 存储每次迭代的历史数据
    history_strategies = []
    history_lambdas = []
    history_total_costs = []

    print("开始影子价格迭代最佳响应算法...")

    for k in range(params.max_iterations):
        prev_strategies_array = np.array([s.to_array() for s in current_strategies])
        prev_lambdas = current_lambdas.copy()

        # --- 阶段一：用户策略更新 ---
        # 顺序即时更新：本轮前面用户的决策会立即影响后续用户
        working_strategies = copy.deepcopy(current_strategies)

        for n in range(params.num_users): # 对于每个用户 n
            best_minimized_L = float('inf')
            best_s_n_candidate = UserStrategy(params.num_servers) # 存储该用户的最佳策略
            current_server_idx = working_strategies[n].get_selected_server_idx()

            # 尝试连接每一个可能的边缘服务器 m_prime
            for m_prime_idx in range(params.num_servers):
                # 在其他用户策略固定时，当前用户可用的剩余计算资源上界
                other_usage = 0.0
                for j in range(params.num_users):
                    if j == n:
                        continue
                    if working_strategies[j].get_selected_server_idx() == m_prime_idx:
                        other_usage += working_strategies[j].f_m[m_prime_idx]
                f_upper_bound = np.clip(1.0 - other_usage, params.min_input_val, 1.0)

                # 假设用户 n 选择 m_prime_idx，并计算在该服务器下的最佳响应
                
                # 临时策略，用于传递给优化函数，初始化为当前用户的当前策略
                temp_s_n_working = copy.deepcopy(working_strategies[n])
                temp_s_n_working.a_m = np.zeros(params.num_servers, dtype=int) # 清空选择，重新设定
                temp_s_n_working.a_m[m_prime_idx] = 1 # 假设选择m_prime_idx
                temp_s_n_working.f_m = np.zeros(params.num_servers) # 清空f_m，重新设定
                temp_s_n_working.b_m = np.zeros(params.num_servers) # 清空b_m，重新设定
                # 初始化可行点，随后做内层交替优化 (f <-> p,b <-> x)
                temp_s_n_working.f_m[m_prime_idx] = np.clip(
                    max(working_strategies[n].f_m[current_server_idx], 0.5) if current_server_idx != -1 else 0.5,
                    params.min_input_val,
                    f_upper_bound
                )
                temp_s_n_working.b_m[m_prime_idx] = max(working_strategies[n].b_m[current_server_idx], 0.5) if current_server_idx != -1 else 0.5
                temp_s_n_working.p = max(working_strategies[n].p, 0.5)

                for _ in range(params.inner_br_iterations):
                    # --- 优化 p_n, b_n_m_prime ---
                    p_n_candidate, b_n_m_prime_candidate = optimize_pb_numerical(
                        temp_s_n_working.x, temp_s_n_working.f_m[m_prime_idx], m_prime_idx,
                        current_lambdas[m_prime_idx], n, params
                    )
                    temp_s_n_working.p = np.clip(p_n_candidate, params.min_input_val, 1.0)
                    temp_s_n_working.b_m[m_prime_idx] = np.clip(b_n_m_prime_candidate, params.min_input_val, 1.0)

                    # --- 优化 f_n_m_prime ---
                    f_n_m_prime_candidate = solve_f_star_analytical(
                        temp_s_n_working.x, temp_s_n_working.p, temp_s_n_working.b_m[m_prime_idx],
                        current_lambdas[m_prime_idx],
                        params.F_total_servers[m_prime_idx], m_prime_idx, n, f_upper_bound, params
                    )
                    temp_s_n_working.f_m[m_prime_idx] = np.clip(f_n_m_prime_candidate, params.min_input_val, f_upper_bound)

                    # --- 优化 x_n ---
                    x_n_candidate = solve_x_star_analytical(
                        temp_s_n_working.f_m[m_prime_idx], temp_s_n_working.p, temp_s_n_working.b_m[m_prime_idx],
                        m_prime_idx, current_lambdas[m_prime_idx], n, params
                    )
                    temp_s_n_working.x = np.clip(x_n_candidate, params.min_x_val, params.max_x_val)

                # 计算在该服务器下的扩展成本 L_n
                current_L = calculate_extended_cost_Ln(temp_s_n_working, m_prime_idx, n, current_lambdas[m_prime_idx], params)
                
                # 比较并选择最佳服务器
                if current_L < best_minimized_L:
                    best_minimized_L = current_L
                    best_s_n_candidate = copy.deepcopy(temp_s_n_working) # 保存最佳策略
            
            # 服务器切换阈值：新服务器收益不明显时保留当前连接，减小周期震荡
            if current_server_idx != -1:
                current_cost = calculate_extended_cost_Ln(
                    working_strategies[n], current_server_idx, n, current_lambdas[current_server_idx], params
                )
                if np.isfinite(current_cost) and np.isfinite(best_minimized_L):
                    if best_minimized_L >= current_cost - params.server_switch_margin:
                        best_s_n_candidate = copy.deepcopy(working_strategies[n])

            # 立即更新用户 n 的策略，影响同一轮后续用户
            working_strategies[n] = best_s_n_candidate

        current_strategies = working_strategies # 本轮阶段一完成

        # --- 阶段二：影子价格更新 ---
        new_lambdas = np.zeros(params.num_servers)
        for m_idx in range(params.num_servers):
            # 计算服务器 m_idx 的总资源占用（比率）
            total_resource_usage_ratio = 0.0
            for n_idx in range(params.num_users):
                if current_strategies[n_idx].get_selected_server_idx() == m_idx:
                     total_resource_usage_ratio += current_strategies[n_idx].f_m[m_idx]
            
            # 口径B：lambda 是 Cost/Hz，次梯度用“实际频率违约量(Hz)”
            # violation_hz = (sum_n f_{n,m} * F_m_total) - F_m_total = F_m_total * (sum_n f_{n,m} - 1)
            violation_hz = params.F_total_servers[m_idx] * (total_resource_usage_ratio - 1.0)
            new_lambdas[m_idx] = np.max([0.0, prev_lambdas[m_idx] + params.gamma * violation_hz])
        
        current_lambdas = new_lambdas

        # --- 收敛检查 ---
        current_strategies_array = np.array([s.to_array() for s in current_strategies])
        strategy_change = np.linalg.norm(current_strategies_array - prev_strategies_array)
        lambda_change = np.linalg.norm(current_lambdas - prev_lambdas)

        history_strategies.append(current_strategies_array)
        history_lambdas.append(current_lambdas)
        
        # 计算总固有成本 (用于监控，不参与优化)
        total_system_cost = 0
        for n_idx in range(params.num_users):
            selected_server = current_strategies[n_idx].get_selected_server_idx()
            if selected_server != -1:
                cost_n = calculate_cost_Jn(current_strategies[n_idx], selected_server, n_idx, params)
                if cost_n == float('inf'): # 如果某个用户成本是无穷大，则系统总成本也视为无穷大
                    total_system_cost = float('inf')
                    break 
                total_system_cost += cost_n
            else: # 用户未选择服务器 (通常这表示算法有问题或用户被完全排挤)
                total_system_cost = float('inf')
                break
        history_total_costs.append(total_system_cost)

        print(f"Iteration {k+1}: Strategy Change = {strategy_change:.6f}, Lambda Change = {lambda_change:.6f}, Total J_n Cost = {total_system_cost:.2f}")

        if strategy_change < params.epsilon_s and lambda_change < params.epsilon_lambda:
            print(f"\n算法在迭代 {k+1} 处收敛！")
            break
    else:
        print(f"\n算法达到最大迭代次数 {params.max_iterations}，未能收敛到指定阈值。")

    return current_strategies, current_lambdas, history_strategies, history_lambdas, history_total_costs

# =============================================================================
# 4. 结果输出与分析 (主函数)
# =============================================================================
if __name__ == "__main__":
    params = SystemParams()
    
    final_strategies, final_lambdas, hist_s, hist_l, hist_costs = solve_nash_equilibrium_shadow_price(params)

    print("\n--- 最终纳什均衡策略 ---")
    for n, s in enumerate(final_strategies):
        selected_server_idx = s.get_selected_server_idx()
        print(f"用户 {n}:")
        print(f"  选择服务器: {'Server ' + str(selected_server_idx) if selected_server_idx != -1 else 'None'}")
        print(f"  模型压缩比例 (x): {s.x:.4f}")
        if selected_server_idx != -1:
            print(f"  计算资源比率 (f): {s.f_m[selected_server_idx]:.4f}")
            print(f"  传输功率比率 (p): {s.p:.4f}")
            print(f"  带宽比率 (b): {s.b_m[selected_server_idx]:.4f}")
            print(f"  最终固有成本 (J_n): {calculate_cost_Jn(s, selected_server_idx, n, params):.2f}")
        else:
            print("  未选择服务器。") 

    print("\n--- 最终影子价格 ---")
    for m, l in enumerate(final_lambdas):
        print(f"服务器 {m}: 影子价格 = {l:.6f}")

    print("\n--- 最终资源利用率 ---")
    for m_idx in range(params.num_servers):
        total_resource_usage_ratio = 0
        num_users_on_server = 0
        for n_idx in range(params.num_users):
            if final_strategies[n_idx].get_selected_server_idx() == m_idx:
                total_resource_usage_ratio += final_strategies[n_idx].f_m[m_idx]
                num_users_on_server += 1
        print(f"服务器 {m_idx}: 总计算资源利用率 = {total_resource_usage_ratio:.4f} (服务用户数: {num_users_on_server})")


    # =============================================================================
    # 5. 可视化结果
    # =============================================================================
    print("\n--- 绘制收敛曲线 ---")
    iterations = np.arange(1, len(hist_costs) + 1)

    plt.figure(figsize=(15, 10))

    # 1. 总固有成本 J_n 随迭代次数的变化
    plt.subplot(3, 1, 1)
    plt.plot(iterations, hist_costs, label='Total System Cost (J_n)', marker='o', markersize=2)
    plt.title('Total System Cost (J_n) vs. Iterations')
    plt.xlabel('Iterations')
    plt.ylabel('Cost')
    plt.grid(True)
    plt.legend()

    # 2. 影子价格 Lambda 随迭代次数的变化
    # 方案A：仅做可视化缩放，显示为微单位(μCost/Hz)，不改变算法计算
    lambda_display_scale = 1e6
    plt.subplot(3, 1, 2)
    hist_l_array = np.array(hist_l)
    for m in range(params.num_servers):
        plt.plot(iterations, hist_l_array[:, m] * lambda_display_scale, label=f'Lambda Server {m}', marker='x', markersize=2)
    plt.title(r'Shadow Prices ($\lambda$) vs. Iterations')
    plt.xlabel('Iterations')
    plt.ylabel('Shadow Price (μCost/Hz)')
    plt.grid(True)
    plt.legend()

    # 3. 策略变化量（收敛性指标）
    plt.subplot(3, 1, 3)
    # 计算每次迭代的策略变化量
    strategy_changes_hist = []
    for i in range(1, len(hist_s)):
        strategy_changes_hist.append(np.linalg.norm(hist_s[i] - hist_s[i-1]))
    
    # 计算每次迭代的影子价格变化量
    lambda_changes_hist = []
    for i in range(1, len(hist_l)):
        lambda_changes_hist.append(np.linalg.norm(hist_l[i] - hist_l[i-1]))

    plt.plot(np.arange(2, len(hist_s) + 1), strategy_changes_hist, label='Strategy Change Norm', color='blue')
    plt.plot(np.arange(2, len(hist_l) + 1), lambda_changes_hist, label='Lambda Change Norm', color='red', linestyle='--')
    plt.axhline(y=params.epsilon_s, color='blue', linestyle=':', label='Strategy Threshold')
    plt.axhline(y=params.epsilon_lambda, color='red', linestyle=':', label='Lambda Threshold')
    
    plt.title('Convergence Metrics vs. Iterations')
    plt.xlabel('Iterations')
    plt.ylabel('Change Norm')
    plt.yscale('log') # 使用对数坐标更容易观察收敛性
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()