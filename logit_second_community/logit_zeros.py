import cmath

import torch
import pickle as pkl
import numpy as np
from enum import Enum

class FixedPointTypes(Enum):
    INTERIOR_ALL = 0
    ONE_X1 = 1

output_file_name = input("Output file: ")

def _sqrt(x):
    if torch.is_tensor(x):
        # force complex so sqrt of a negative discriminant doesn't nan out
        return torch.sqrt(x if x.is_complex() else x.to(torch.complex64))
    return cmath.sqrt(x)   # scalar constant like 3 -> python complex

def find_optimal_step_size(step, beta: torch.Tensor, a,b,c,d, replete_matrix, deplete_matrix, m,theta, grad, fn, fv):
    delta = - grad

    beta_guess = beta.detach().clone().requires_grad_(True)
    alpha = step

    n_star = (1/(beta_guess + alpha * delta) * (1 + theta) * torch.log((m - theta) / (theta * (m + 1))) - b - d * (1 + theta)) / (a + c * (1 + theta))
    xagg_star = 1 / (1+theta)

    x_vec = torch.tensor([[xagg_star], [1-xagg_star]])
    a_mat = n_star * replete_matrix + (1-n_star) * deplete_matrix
    reward_mat = torch.matmul(a_mat, x_vec)
    pi_C = reward_mat[0][0]
    pi_D = reward_mat[1][0]
    g = pi_C - pi_D
    dgdxo = 1 / (1 + m) * (a * n_star + b)
    dgdxt = m * dgdxo
    dgdn = a * xagg_star + c
    dftdxo = (beta_guess + alpha * delta) * torch.e**((beta_guess + alpha * delta) * (pi_C + pi_D)) * dgdxo / (torch.e ** ((beta_guess + alpha * delta) * (pi_C)) + torch.e ** ((beta_guess + alpha * delta) * (pi_D))) ** 2
    dftdxt = m * dftdxo - 1
    dftdn = (beta_guess + alpha * delta) * torch.e ** ((beta_guess + alpha * delta) * (pi_C + pi_D)) * dgdn / (torch.e ** ((beta_guess + alpha * delta) * pi_C) + torch.e ** ((beta_guess + alpha * delta) * pi_D)) ** 2

    fn_val = fn(g, dgdxo, dgdxt, dgdn, dftdxo, dftdxt, dftdn, m, theta, n_star)
    out = fn_val ** torch.tensor(2)
    out.backward(retain_graph=True)
    steps = 0
    while fn_val ** 2 > (fv + 0.00001 * beta_guess.grad * alpha * delta)**2 and steps < 6:
        alpha = 0.1 * alpha

        delta = - beta_guess.grad

        beta_guess.grad = None
    
        n_star = (1/(beta_guess + alpha * delta) * (1 + theta) * torch.log((m - theta) / (theta * (m + 1))) - b - d * (1 + theta)) / (a + c * (1 + theta))
        xagg_star = 1 / (1+theta)
    
        x_vec = torch.tensor([[xagg_star], [1-xagg_star]])
        a_mat = n_star * replete_matrix + (1-n_star) * deplete_matrix
        reward_mat = torch.matmul(a_mat, x_vec)
        pi_C = reward_mat[0][0]
        pi_D = reward_mat[1][0]
        g = pi_C - pi_D
        dgdxo = 1 / (1 + m) * (a * n_star + b)
        dgdxt = m * dgdxo
        dgdn = a * xagg_star + c
        f_2_logit_term = torch.sigmoid(beta_guess * g)

        dftdxo = beta_guess * dgdxo * f_2_logit_term * (1-f_2_logit_term)
        dftdxt = m * dftdxo - 1
        dftdn = beta_guess * dgdn * f_2_logit_term * (1-f_2_logit_term)    
        fn_val = fn(g, dgdxo, dgdxt, dgdn, dftdxo, dftdxt, dftdn, m, theta, n_star)
        out = fn_val ** torch.tensor(2)
        out.backward(retain_graph=True)
        steps += 1
    return alpha
    




def find_beta_eigen_zeros (num_iterations, step_size, theta, m, replete_matrix: torch.tensor, deplete_matrix: torch.tensor, fn, fp_type, beta_guess_init=1., tolerance=1e-04):
    beta_guess = torch.tensor([beta_guess_init], requires_grad=True)
    beta_start = beta_guess_init
    xagg_star = torch.tensor (1. / (1. + theta))

    R0 = deplete_matrix[0][0]
    S0 = deplete_matrix[0][1]
    T0 = deplete_matrix[1][0]
    P0 = deplete_matrix[1][1]

    R1 = replete_matrix[0][0]
    S1 = replete_matrix[0][1]
    T1 = replete_matrix[1][0]
    P1 = replete_matrix[1][1]
    delrt = R0 - T0
    delsp = S0 - P0
    deltr = T1 - R1
    delps = P1 - S1

    a = delsp - delrt + delps - deltr
    b = delrt - delsp
    c = - (delsp + delps)
    d = delsp

    it = 0
    step = step_size

    eigs = []

    grad_ret = 0
    fn_ret = 0
    fn_val_prev = 0
    for it in range(num_iterations):
        if beta_guess < 0:
            beta_guess = torch.tensor(0., requires_grad=True)
        def get_fn_val(beta):
            g_target = (1 / beta) * torch.log((m - theta) / (theta * (m + 1)))
            n_star = - (b + d * (1 + theta)) / (a + c * (1 + theta))
            if fp_type == FixedPointTypes.ONE_X1:
                if m > theta:
                    n_star = ((1 + theta) * g_target - b - d * (1 + theta)) / (a + c * (1 + theta))
                else:
                    n_star = torch.inf
            x_vec = torch.tensor([[xagg_star], [1-xagg_star]])
            a_mat = n_star * replete_matrix + (1-n_star) * deplete_matrix
            reward_mat = torch.matmul(a_mat, x_vec)
            pi_C = reward_mat[0][0]
            pi_D = reward_mat[1][0]
            g = a * n_star * xagg_star + b * xagg_star + c * n_star + d
            dgdxo = 1 / (1 + m) * (a * n_star + b)
            dgdxt = m * dgdxo
            dgdn = a * xagg_star + c
    
            f_2_logit_term = torch.sigmoid(beta_guess * g)
            
            dftdxo = beta_guess * dgdxo * f_2_logit_term * (1-f_2_logit_term)
            dftdxt = m * dftdxo - 1
            dftdn = beta_guess * dgdn * f_2_logit_term * (1-f_2_logit_term)
    
            return fn(g, dgdxo, dgdxt, dgdn, dftdxo, dftdxt, dftdn, m, theta, n_star)
        fn_val = get_fn_val(beta_guess)
        out = fn_val ** torch.tensor(2.)
        eigs.append(fn_val)
        beta_guess.grad = None
        out.backward(retain_graph=True)
        if len(eigs) > 1 and torch.sign(eigs[-1].real) != torch.sign(eigs[-2].real):
            step = find_optimal_step_size(step, beta_guess, a, b, c, d, replete_matrix, deplete_matrix, m, theta, beta_guess.grad, fn, fn_val)
        if step < 0.0001 or abs(fn_val) < tolerance or it == num_iterations - 1:
            grad_ret = beta_guess.grad
            fn_ret = fn_val
            break
        with torch.no_grad():
            beta_guess.copy_(beta_guess - max(min(beta_guess.grad * step, 3.), -3.))
        if step < 0.000001:
            break
        fn_val_prev = fn_val.detach().clone()
    return (beta_guess, grad_ret, fn_ret)

def bisect_search_beta(num_max_iterations, theta, m, replete_matrix, deplete_matrix, fn, fp_type, beta_init, search_direction, fn_beta, dout_dbeta):
    nudge_size = 0.01

    grad_sample = dout_dbeta
    beta_guess = torch.tensor(beta_init, requires_grad=True)

    xagg_star = torch.tensor (1. / (1. + theta))
            
    R0 = deplete_matrix[0][0]
    S0 = deplete_matrix[0][1]
    T0 = deplete_matrix[1][0]
    P0 = deplete_matrix[1][1]

    R1 = replete_matrix[0][0]
    S1 = replete_matrix[0][1]
    T1 = replete_matrix[1][0]
    P1 = replete_matrix[1][1]
    delrt = R0 - T0
    delsp = S0 - P0
    deltr = T1 - R1
    delps = P1 - S1

    a = delsp - delrt + delps - deltr
    b = delrt - delsp
    c = - (delsp + delps)
    d = delsp

    def get_fn_val(beta):
        g_target = (1 / beta) * torch.log((m - theta) / (theta * (m + 1)))
        n_star = - (b + d * (1 + theta)) / (a + c * (1 + theta))
        if fp_type == FixedPointTypes.ONE_X1:
            if m > theta:
                n_star = ((1 + theta) * g_target - b - d * (1 + theta)) / (a + c * (1 + theta))
            else:
                n_star = torch.inf
        x_vec = torch.tensor([[xagg_star], [1-xagg_star]])
        a_mat = n_star * replete_matrix + (1-n_star) * deplete_matrix
        reward_mat = torch.matmul(a_mat, x_vec)
        pi_C = reward_mat[0][0]
        pi_D = reward_mat[1][0]
        g = a * n_star * xagg_star + b * xagg_star + c * n_star + d
        dgdxo = 1 / (1 + m) * (a * n_star + b)
        dgdxt = m * dgdxo
        dgdn = a * xagg_star + c

        f_2_logit_term = torch.sigmoid(beta_guess * g)
        
        dftdxo = beta_guess * dgdxo * f_2_logit_term * (1-f_2_logit_term)
        dftdxt = m * dftdxo - 1
        dftdn = beta_guess * dgdn * f_2_logit_term * (1-f_2_logit_term)

        return fn(g, dgdxo, dgdxt, dgdn, dftdxo, dftdxt, dftdn, m, theta, n_star)

    grad_sample = dout_dbeta
    while (search_direction == 0 and torch.sign(grad_sample) == 1) or (search_direction == 1 and torch.sign(grad_sample) == -1):
            
        fn_val = get_fn_val(beta_guess)
        out = fn_val.real ** torch.tensor(2.)

        beta_guess.grad = None
        out.backward(retain_graph=True)
        with torch.no_grad():
            grad_sample = beta_guess.grad
            if search_direction == 0:
                beta_guess.copy_(beta_guess - nudge_size)
            else:
                beta_guess.copy_(beta_guess + nudge_size)


    fv = 1
    low_beta = beta_guess.detach().clone()
    if search_direction == 0:
        low_beta = torch.tensor(0.01)
    low_fn_val = get_fn_val(low_beta)
    
    
    high_beta = beta_guess.detach().clone()
    high_fn_val = get_fn_val(high_beta)
    if search_direction == 1:
        i = 2.
        while torch.sign(high_fn_val) == torch.sign(low_fn_val) and high_beta < 10:
            high_beta = i ** 2 * beta_guess.detach().clone()
            high_fn_val = get_fn_val(high_beta)
            i += 1
    if high_beta > 10:
        return torch.inf
    it = 0
    while torch.abs(fv) > 0.001 and it < num_max_iterations:
        beta_mid = (low_beta + high_beta) / 2.
        
        fn_mid = get_fn_val(beta_mid)
        fv = fn_mid

        if torch.sign(high_fn_val) == torch.sign(fn_mid):
            high_beta = beta_mid.detach().clone()
            high_fn_val = fn_mid.detach().clone()

        else:
            low_beta = beta_mid.detach().clone()
            low_fn_val = fn_mid.detach().clone()
        it += 1
    return high_beta


def cond1 (g, dgdxo, dgdxt, dgdn, dftdxo, dftdxt, dftdn, m, theta, n_star):
    return g - dftdxt
def cond2 (g, dgdxo, dgdxt, dgdn, dftdxo, dftdxt, dftdn, m, theta, n_star):
    return -g * dftdxt - n_star * (1-n_star) * (1+theta) * m * dftdn
def cond4 (g, dgdxo, dgdxt, dgdn, dftdxo, dftdxt, dftdn, m, theta, n_star):
    return dftdxt

replete_matrix = torch.tensor([[3, 0], [4, 4]])
deplete_matrix = torch.tensor([[4, 1], [0, 0]])
theta = torch.tensor(0.30)
low_m = torch.tensor(0.55)
m_incr = torch.tensor(0.01)

out_matr = np.zeros((int (((10. - low_m) / m_incr).item()), 1))
ind = 0
while low_m < 10.:
    (cond4_beta, cond4_grad, cond4_fn_val) = find_beta_eigen_zeros(100000, .1, theta, low_m, replete_matrix, deplete_matrix, cond4, FixedPointTypes.ONE_X1, beta_guess_init=0.3, tolerance=1e-03)

    out_matr[ind,0] = min(cond4_beta)
    ind += 1

    low_m += m_incr

with open(output_file_name, "w+b") as file:
    pkl.dump(out_matr, file)