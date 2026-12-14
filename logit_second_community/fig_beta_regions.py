import pickle as pkl
import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt

font = {'family' : 'normal',
        'size'   : 14}

matplotlib.rc('font', **font)

file_name = input("file name: ")

obj = None
with open(file_name, "rb") as file:
    obj = pkl.load(file)

m_space = np.arange(0.55, 10.0, 0.01)

replete_matrix = torch.tensor([[3, 0], [4, 4]])
deplete_matrix = torch.tensor([[4, 1], [0, 0]])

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

low_bound = (1.3) * np.log ((m_space - 0.3)/(0.3 * (m_space + 1))) / (b + d * (1.3))

beta_cond_bounds = obj[:,0]

fig = plt.figure()

ax_main = fig.add_axes((0.1, 0.1, 0.8, 0.8))

ax_main.fill_between(m_space, np.array(beta_cond_bounds), 5, color="yellow")
ax_main.fill_between(m_space, np.array(beta_cond_bounds), 0, color="green")
ax_main.fill_between(m_space, np.array(low_bound), 0, color="red")
a
ax_main.set_xlabel(r"$m$")
ax_main.set_ylabel(r"$\beta$")
ax_main.set_xlim(0.55,10.)
ax_main.set_ylim(0,5)

plt.show()