import streamlit as st
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
import time

# ============ 解决中文乱码 ============
# 配置 Matplotlib 支持中文显示（微软雅黑、黑体等）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'WenQuanYi Micro Hei']
# 解决负号 '-' 显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False

# ============ 物理参数 ============
Lx, Ly = 2.0, 1.0
nx, ny = 200, 100
x = np.linspace(0, Lx, nx)
y = np.linspace(0, Ly, ny)
X, Y = np.meshgrid(x, y)

D, U0, tau_v = 0.006, 0.8, 12.0
dt_phys = 0.01
steps_per_frame_base = max(1, int(0.04 / dt_phys))
dt = 0.04 / steps_per_frame_base

# ============ 初始化会话状态 ============
if 'running' not in st.session_state:
    st.session_state.running = False
if 't_phys' not in st.session_state:
    st.session_state.t_phys = 0.0
if 'c_field' not in st.session_state:
    st.session_state.c_field = np.zeros((ny, nx))
if 't_hist' not in st.session_state:
    st.session_state.t_hist = []
if 'left_hist' not in st.session_state:
    st.session_state.left_hist = []
if 'right_hist' not in st.session_state:
    st.session_state.right_hist = []
if 'alpha' not in st.session_state:
    st.session_state.alpha = 0.5


# ============ 辅助函数 ============
def compute_avg(c_field, alpha):
    sep_col = int(round(alpha * nx))
    sep_col = max(1, min(nx - 1, sep_col))
    left_avg = np.mean(c_field[:, :sep_col])
    right_avg = np.mean(c_field[:, sep_col:])
    return left_avg, right_avg


def simulate_step(c_cur, t_now, alpha):
    xv, yv = X, Y
    decay = np.exp(-t_now / tau_v)
    u_vel = -U0 * np.sin(np.pi * xv / Lx) * np.cos(np.pi * yv / Ly) * decay
    v_vel = U0 * np.cos(np.pi * xv / Lx) * np.sin(np.pi * yv / Ly) * decay

    x_back = xv - u_vel * dt
    y_back = yv - v_vel * dt
    x_back = np.clip(x_back, 0, Lx)
    y_back = np.clip(y_back, 0, Ly)

    points = np.column_stack((y_back.flatten(), x_back.flatten()))
    interp = RegularGridInterpolator((y, x), c_cur, method='linear', bounds_error=False, fill_value=0)
    c_adv = interp(points).reshape(c_cur.shape)

    sigma = np.sqrt(2 * D * dt) / (Lx / nx)
    c_cur = gaussian_filter(c_adv, sigma=sigma)

    t_now += dt
    return c_cur, t_now


# ============ 页面布局 ============
st.set_page_config(page_title="冷热水混合模拟", layout="wide")

st.markdown("### 🌡️ 冷热水混合在线模拟（带实时数据与速度控制）")

with st.sidebar:
    st.subheader("参数设置")
    Th = st.number_input("左侧初始温度 (°C)", min_value=0.0, max_value=100.0, value=80.0, step=1.0)
    Tc = st.number_input("右侧初始温度 (°C)", min_value=0.0, max_value=100.0, value=0.0, step=1.0)
    m_left = st.number_input("左侧质量 (kg)", min_value=0.1, value=1.0, step=0.1)
    m_right = st.number_input("右侧质量 (kg)", min_value=0.1, value=1.0, step=0.1)

    st.divider()
    speed_factor = st.slider("运行速度 (倍)", min_value=0.5, max_value=10.0, value=1.0, step=0.5)

    if st.button("开始混合 / 重置"):
        st.session_state.running = not st.session_state.running
        if st.session_state.running:
            alpha = m_left / (m_left + m_right)
            st.session_state.alpha = alpha
            st.session_state.c_field = np.where(X < alpha * Lx, 1.0, 0.0)
            st.session_state.t_phys = 0.0
            st.session_state.t_hist = []
            st.session_state.left_hist = []
            st.session_state.right_hist = []

col1, col2 = st.columns([2, 1])

plot_container = col1.empty()
chart_container = col2.empty()
info_container = col2.empty()

# ============ 主循环动画区域 ============
if st.session_state.running:
    t_max = 60.0
    T_final = (m_left * Th + m_right * Tc) / (m_left + m_right)

    RENDER_INTERVAL = 0.05
    STEPS_PER_RENDER = max(1, int(RENDER_INTERVAL / dt * speed_factor))

    while st.session_state.running and st.session_state.t_phys < t_max:
        for _ in range(STEPS_PER_RENDER):
            st.session_state.c_field, st.session_state.t_phys = simulate_step(
                st.session_state.c_field, st.session_state.t_phys, st.session_state.alpha
            )

        t_now = st.session_state.t_phys
        c_cur = st.session_state.c_field

        l_avg, r_avg = compute_avg(c_cur, st.session_state.alpha)
        st.session_state.t_hist.append(t_now)
        st.session_state.left_hist.append(l_avg)
        st.session_state.right_hist.append(r_avg)

        temp_left = Tc + l_avg * (Th - Tc)
        temp_right = Tc + r_avg * (Th - Tc)

        # ----- 渲染热力图 -----
        fig1, ax1 = plt.subplots(figsize=(6, 3))
        im = ax1.imshow(c_cur, extent=[0, Lx, 0, Ly], origin='lower', cmap='plasma', vmin=0, vmax=1)
        ax1.set_title(f"当前时间: {t_now:.2f} 秒")
        ax1.axis('off')

        # >>>>>>> 核心修改部分开始 <<<<<<<
        # 1. 删除了 label='温度占比'
        # 2. 将 ticks 映射为实际的左侧温度 (Th) 和右侧温度 (Tc)
        cbar = plt.colorbar(im, ax=ax1, ticks=[0, 0.5, 1])
        cbar.ax.set_yticklabels([f'{Tc:.0f}°C', f'{(Th + Tc) / 2:.0f}°C', f'{Th:.0f}°C'])
        # >>>>>>> 核心修改部分结束 <<<<<<<

        sep_x = st.session_state.alpha * Lx
        ax1.axvline(x=sep_x, color='black', linestyle='--', linewidth=2, label='初始分隔线')

        with plot_container:
            st.pyplot(fig1)
            plt.close(fig1)

        # ----- 渲染温度变化曲线 -----
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        t_hist = st.session_state.t_hist
        ax2.plot(t_hist, st.session_state.left_hist, 'r-', label='左侧 (热水)')
        ax2.plot(t_hist, st.session_state.right_hist, 'b-', label='右侧 (冷水)')
        ax2.plot([0, max(60, t_hist[-1])], [0.5, 0.5], 'g--', alpha=0.5, label='平衡中点')
        ax2.set_xlim(0, max(60, max(t_hist)))
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        ax2.set_title("冷热水平均温度变化")

        with chart_container:
            st.pyplot(fig2)
            plt.close(fig2)

        # ----- 文字/数字数据看板 -----
        with info_container.container():
            m1, m2, m3 = st.columns(3)
            m1.metric(label="左侧温度", value=f"{temp_left:.1f} °C")
            m2.metric(label="右侧温度", value=f"{temp_right:.1f} °C")
            m3.metric(label="平衡温度", value=f"{T_final:.1f} °C")
            st.caption(f"⏱️ 当前模拟进度: {t_now:.1f} / {t_max} s (速度 {speed_factor}x)")

        time.sleep(RENDER_INTERVAL)

    st.session_state.running = False
    st.rerun()