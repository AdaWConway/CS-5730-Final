import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import odeint
from dynamics import dXdt

font = {'family' : 'normal',
        'size'   : 14}

matplotlib.rc('font', **font)

replete_matrix = np.array([[3, 0], [4, 4]])
deplete_matrix = np.array([[4, 1], [0, 0]])

m_baseline = 0.

beta_baseline = 0.

x1_start = 0.74
x2_start = 0.3
n_start = 0.3
theta = 0.3
alpha = 0

m_stable = 0.55
beta_stable = 2.5

time_space = np.linspace(0,1000,100000)

traj_baseline = odeint(dXdt, [x1_start, x2_start, n_start], time_space, (deplete_matrix, replete_matrix, theta, m_baseline, alpha, beta_baseline))
traj_stable = odeint(dXdt, [x1_start, x2_start, n_start], time_space, (deplete_matrix, replete_matrix, theta, m_stable, alpha, beta_stable))

fig = plt.figure()
ax_main = fig.add_subplot(projection="3d")

ax_main.plot3D(traj_baseline[:,0], traj_baseline[:,1], traj_baseline[:,2], c="red", ls="--", label=r"Baseline $m = \beta = 0$")
ax_main.plot3D(traj_stable[:,0], traj_stable[:,1], traj_stable[:,2], c="blue", ls="-", label=r"Stable $m = 0.55$,  $\beta = 2.5$")
ax_main.set_xlabel(r"$x_{\rm{H}}$")
ax_main.set_ylabel(r"$x_{\rm{AI}}$")
ax_main.set_zlabel(r"$n$")
ax_main.set_xlim(0,1)
ax_main.set_ylim(0,1)
ax_main.set_zlim(0,1)
ax_main.view_init(30, 45)
ax_main.legend()

plt.show()