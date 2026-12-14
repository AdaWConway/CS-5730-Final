import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import numpy as np
from scipy.integrate import odeint
from dynamics import dXdt


time_space = np.linspace(0,1000,1000000)

R0_init = 4. # input("Enter R0: ")
R1_init = 3 # input("Enter R1: ")

S0_init = 1. # input("Enter S0: ")
S1_init = 0 # input("Enter S1: ")

T0_init = 0 # input("Enter T0: ")
T1_init = 4. # input("Enter T1: ")

P0_init = 0 # input("Enter P0: ")
P1_init = 4. # input("Enter P1: ")

fig = plt.figure()
ax_plt = fig.add_subplot(projection='3d')    

ax_x1 = fig.add_axes([0.05, 0.1, 0.0225, 0.63])
x1_slider = Slider(
    ax=ax_x1,
    label="x1`",
    valmin=0,
    valmax=1,
    valinit=0,
    orientation="vertical"
)

ax_n = fig.add_axes([0.11, 0.1, 0.0225, 0.63])
n_slider = Slider(
    ax=ax_n,
    label="n",
    valmin=0,
    valmax=1,
    valinit=0,
    orientation="vertical"
)

ax_x2 = fig.add_axes([0.13, 0.1, 0.0225, 0.63])
x2_slider = Slider(
    ax         = ax_x2,
    label      = "x2",
    valmin     = 0,
    valmax     = 1,
    valinit    = 0.5,
    orientation= 'vertical'
)
ax_R0 = fig.add_axes([0.79,0.5,0.0225,0.3])
R0_slider = Slider(
    ax=ax_R0,
    label="R0",
    valmin=0,
    valmax=10,
    valinit=R0_init,
    orientation="vertical"
)

ax_R1 = fig.add_axes([0.81,0.5,0.0225,0.3])
R1_slider = Slider(
    ax=ax_R1,
    label="R1",
    valmin=0,
    valmax=10,
    valinit=R1_init,
    orientation="vertical"
)

ax_S0 = fig.add_axes([0.83,0.5,0.0225,0.3])
S0_slider = Slider(
    ax=ax_S0,
    label="S0",
    valmin=0,
    valmax=10,
    valinit=S0_init,
    orientation="vertical"
)

ax_S1 = fig.add_axes([0.85,0.5,0.0225,0.3])
S1_slider = Slider(
    ax=ax_S1,
    label="S1",
    valmin=0,
    valmax=10,
    valinit=S1_init,
    orientation="vertical"
)

ax_alpha = fig.add_axes([0.87,0.5,0.0225,0.3])
alpha_slider = Slider(
    ax=ax_alpha,
    label="Alpha",
    valmin=0,
    valmax=1,
    valinit=0,
    orientation="vertical"
)

ax_beta = fig.add_axes([0.89,0.5,0.0225,0.3])
beta_slider = Slider(
    ax=ax_beta,
    label="Beta",
    valmin=0,
    valmax=5,
    valinit=0,
    orientation="vertical"
)

ax_T0 = fig.add_axes([0.79,0.1,0.0225,0.3])
T0_slider = Slider(
    ax=ax_T0,
    label="T0",
    valmin=0,
    valmax=10,
    valinit=T0_init,
    orientation="vertical"
)

ax_T1 = fig.add_axes([0.81,0.1,0.0225,0.3])
T1_slider = Slider(
    ax=ax_T1,
    label="T1",
    valmin=0,
    valmax=10,
    valinit=T1_init,
    orientation="vertical"
)

ax_P0 = fig.add_axes([0.83,0.1,0.0225,0.3])
P0_slider = Slider(
    ax=ax_P0,
    label="P0",
    valmin=0,
    valmax=10,
    valinit=P0_init,
    orientation="vertical"
)

ax_P1 = fig.add_axes([0.85,0.1,0.0225,0.3])
P1_slider = Slider(
    ax=ax_P1,
    label="P1",
    valmin=0,
    valmax=10,
    valinit=P1_init,
    orientation="vertical"
)

ax_m = fig.add_axes([0.87, 0.1, 0.0225, 0.3])
m_slider = Slider(
    ax = ax_m,
    label="m",
    valmin = 0,
    valmax=10,
    valinit=0.55,
    orientation="vertical"
)

ax_theta = fig.add_axes([0.89, 0.1, 0.0225, 0.3])
theta_slider = Slider(
    ax = ax_theta,
    label="theta",
    valmin = 0,
    valmax=10,
    valinit=0.2,
    orientation="vertical"
)

def pi_C_D_star(replete_matrix, deplete_matrix, theta):
    R0 = deplete_matrix[0,0]
    S0 = deplete_matrix[0,1]
    T0 = deplete_matrix[1,0]
    P0 = deplete_matrix[1,1]

    R1 = replete_matrix[0,0]
    S1 = replete_matrix[0,1]
    T1 = replete_matrix[1,0]
    P1 = replete_matrix[1,1]

    delrt = R0 - T0
    delsp = S0 - P0
    deltr = T1 - R1
    delps = P1 - S1

    a = delsp - delrt + delps - deltr
    b = delrt - delsp
    c = - (delsp + delps)
    d = delsp

    n = - (b + d * (1 + theta)) / (a + c * (1 + theta))
    x = 1 / (1 + theta)

    f = lambda Q0, Q1: Q0 + n * (Q1 - Q0)
    return (x * f(R0, R1) + (1-x) * f(S0, S1), x * f(T0, T1) + (1-x) * f(P0, P1))

def update(_):
    ax_plt.cla()
    deplete_matrix = np.array([[R0_slider.val, S0_slider.val], [T0_slider.val, P0_slider.val]])
    replete_matrix = np.array([[R1_slider.val, S1_slider.val], [T1_slider.val, P1_slider.val]])
    (pi_c_star, pi_d_star) = pi_C_D_star(replete_matrix, deplete_matrix, theta_slider.val)
    R0 = deplete_matrix[0,0]
    S0 = deplete_matrix[0,1]
    T0 = deplete_matrix[1,0]
    P0 = deplete_matrix[1,1]

    R1 = replete_matrix[0,0]
    S1 = replete_matrix[0,1]
    T1 = replete_matrix[1,0]
    P1 = replete_matrix[1,1]

    delrt = R0 - T0
    delsp = S0 - P0
    deltr = T1 - R1
    delps = P1 - S1

    a = delsp - delrt + delps - deltr
    b = delrt - delsp
    c = - (delsp + delps)
    d = delsp
    x2_star = 1/2
    x1_star = (1+m_slider.val) / (1+theta_slider.val) - x2_star * m_slider.val
    n_star = - (b + d * (1 + theta_slider.val)) / (a + c * (1 + theta_slider.val))
    
    ax_plt.set_xlim(0,1)
    ax_plt.set_ylim(0,1)
    ax_plt.set_zlim(0,1)
    ax_plt.set_xlabel(r"$x_{\rm{H}}$")
    ax_plt.set_ylabel(r"$x_{\rm{AI}}$")
    ax_plt.set_zlabel(r"$n$")

    g_target = (1/beta_slider.val) * np.log((m_slider.val - theta_slider.val) / (theta_slider.val * (m_slider.val + 1)))
    print(g_target)
    dgdn = (a + c * (1 + theta_slider.val)) / (1 + theta_slider.val)
    print("dgdn: " + str(dgdn))
    traj = odeint(dXdt, [x1_slider.val, x2_slider.val, n_slider.val], time_space, (deplete_matrix, replete_matrix, theta_slider.val, m_slider.val, alpha_slider.val, beta_slider.val))

    f_2_logit_term = (np.exp(beta_slider.val * g_target)) / (1 + np.exp(beta_slider.val * g_target))
    n_star = ((1/beta_slider.val) * np.log((m_slider.val - theta_slider.val) / (theta_slider.val * (m_slider.val + 1))) * (1 + theta_slider.val) - b - d * (1 + theta_slider.val)) / (a + c * (1+theta_slider.val))
    dftdxo = beta_slider.val * (1 / (1 + m_slider.val)) * (a * n_star + b) * f_2_logit_term * (1-f_2_logit_term)
    dftdxt = m_slider.val * dftdxo - 1.

    print("dftdxt: " + str(dftdxt))
    ax_plt.plot3D(traj[:,0], traj[:,1], traj[:,2], c="r")
    ax_plt.scatter3D(1, (1+m_slider.val) / (m_slider.val * (1 + theta_slider.val)) - 1/m_slider.val, ((1/beta_slider.val) * np.log((m_slider.val - theta_slider.val) / (theta_slider.val * (m_slider.val + 1))) * (1 + theta_slider.val) - b - d * (1 + theta_slider.val)) / (a + c * (1+theta_slider.val)), c="blue")
    # ax_plt.scatter3D(x1_star, x2_star, n_star, c="black")

x1_slider.on_changed(update)
n_slider.on_changed(update)
R0_slider.on_changed(update)
R1_slider.on_changed(update)

S0_slider.on_changed(update)
S1_slider.on_changed(update)

T0_slider.on_changed(update)
T1_slider.on_changed(update)

P0_slider.on_changed(update)
P1_slider.on_changed(update)

m_slider.on_changed(update)
theta_slider.on_changed(update)
x2_slider.on_changed(update)
alpha_slider.on_changed(update)
beta_slider.on_changed(update)

plt.show()