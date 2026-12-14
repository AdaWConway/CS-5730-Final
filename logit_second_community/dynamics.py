import numpy as np

def dXdt(x, _, deplete_matrix, replete_matrix, theta, m, alpha, beta):
    x1 = x[0]
    x2 = x[1]
    n = x[2]
    agg_x_exp = (x1 * (1-alpha) + alpha * x2 * m) / (1-alpha + alpha * m)
    agg_x = (x1 + x2 * m) / (1 + m)
    x_matr = np.array([[agg_x], [1-agg_x]])
    matr_payoff = n * replete_matrix + (1-n) * deplete_matrix
    payoff_vec = matr_payoff @ x_matr
    g = np.array([[1,-1]]) @ payoff_vec
    pi_c = payoff_vec[0,0]
    pi_d = payoff_vec[1,0]
    logit_eq = np.exp(beta * np.float64(pi_c)) / (np.exp(beta * np.float64(pi_c)) + np.exp(beta * np.float64(pi_d)))

    R0 = deplete_matrix[0,0]
    S0 = deplete_matrix[0,1]
    T0 = deplete_matrix[1,0]
    P0 = deplete_matrix[1,1]

    delrt = R0 - T0
    delsp = S0 - P0
    b = delrt - delsp
    d = delsp

    K = max(b ** 2 + 2 * b * d + d ** 2, d ** 2)


    return np.array([agg_x_exp * (1-x1) * (K+np.float64(g[0,0])) - x1 * (1 - agg_x_exp) * (K-np.float64(g[0,0])),
                     logit_eq - x2,
                     n * (1-n) * ((theta * x1 - (1-x1)) + m * (theta * x2 - (1 - x2)))])