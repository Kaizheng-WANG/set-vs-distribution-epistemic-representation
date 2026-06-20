import numpy as np
from scipy.optimize import minimize
import itertools
from itertools import chain, combinations
from tqdm import tqdm

eps = 1e-12

####### generalized Hartley #######
def get_power_set(C):
    power_set = []
    for r in range(0, C+1):
        subsets = itertools.combinations(range(C), r)
        power_set.extend([list(subset) for subset in subsets if len(subset) > 1])
    return power_set


def get_all_subsets(s):
    return [list(subset) for subset in chain.from_iterable(combinations(s, r) for r in range(1, len(s)+1))]


def compute_gh_measure(probs_lower, probs_upper):

    num_sample, num_class = probs_lower.shape

    # Compute the power set including cardinality >=2
    power_set = get_power_set(num_class)
    GH = 0.0
    for setB in power_set:
        m_setB = 0.0
        subsetsB = get_all_subsets(setB)
        for setA in subsetsB:
            c_setA = np.zeros((num_sample, num_class))
            c_setA[:, setA] = 1.0
            v_setA = np.maximum(np.sum(probs_lower * c_setA, axis=-1), 1 - np.sum(probs_upper * (1 - c_setA), axis=-1))
            m_setB = m_setB + (np.power(-1.0, int(len(setB)-len(setA)))*v_setA)
        
        gh_setB = m_setB*np.log2(len(setB))
        GH = gh_setB + GH 

    uncertainty = dict()
    uncertainty['EU'] = GH     
    return uncertainty


####### generalized Shannon entropy #######
def compute_intersection_probability(probs_lower, probs_upper):
    alpha_num = 1.0 - np.sum(probs_lower, axis=-1, keepdims=True)
    alpha_denom = np.sum(probs_upper-probs_lower, axis=-1, keepdims=True)
    
    alpha = alpha_num/alpha_denom

    intersection_probs = probs_upper * alpha + (1.0-alpha) * probs_lower

    return intersection_probs

def min_max_entropy(l, u, x0, delta=1e-5):
    n = len(l)
    u_clip = np.clip(u, delta, np.max(u))

    bounds = [(l[i], u_clip[i]) for i in range(n)]

    def safe_entropy(x):
        x = np.clip(x, eps, 1)
        return -np.sum(x*np.log2(x))

    def objective_min(x):
        return safe_entropy(x)

    def objective_max(x):
        return -safe_entropy(x)
        # Constraint function
    def constraint(x):
        return np.sum(x) - 1

    problem = {'type': 'eq', 'fun': constraint}
    sol1 = minimize(objective_min, x0, method='SLSQP', bounds=bounds, constraints=problem,)
    sol2 = minimize(objective_max, x0, method='SLSQP', bounds=bounds, constraints=problem)

    return sol1.fun, -sol2.fun


def min_max_entropy_calculation_avg(probs_lower, probs_upper, probs_avg):
    # Compute the uncertainty measures
    mins = list()
    maxs = list()

    for i in range(probs_lower.shape[0]):
        x0 = probs_avg[i, :]
        min, max = min_max_entropy(probs_lower[i, :], probs_upper[i, :], x0)
        if min is None or max is None:
            print(str(i), ": No valid solution found.")
        else:
            mins.append(min)
            maxs.append(max)
    uncertainty = {
        'TU': np.array(maxs),
        'EU': np.array(maxs) - np.array(mins),
        'AU': np.array(mins)
    }
    return uncertainty

####### maximum mean imprecision #######
def get_proper_nonempty_power_set(num_class):
    classes = list(range(num_class))
    return list(list(subset) for subset in chain.from_iterable(
        combinations(classes, r) for r in range(1, num_class)
    ))

def mmi_calculation(probs_lower, probs_upper):

    num_sample, num_class = probs_lower.shape

    power_set = get_proper_nonempty_power_set(num_class)
    
    lower_probability_list = []
    for setA in power_set:
        c_setA = np.zeros((num_sample, num_class))
        c_setA[:, setA] = 1.0
        v_setA = np.maximum(np.sum(probs_lower*c_setA, axis=-1), 1 - np.sum(probs_upper*(1-c_setA), axis=-1))
        lower_probability_list.append(v_setA)
    
    # Build a lookup for fast complement indexing
    subset_index_map = {frozenset(s): i for i, s in enumerate([set(s) for s in power_set])}
    upper_probability_list = []

    for s in power_set:
        complement = frozenset(set(range(num_class)) - set(s))
        comp_idx = subset_index_map[complement]
        upper_v = 1.0 - lower_probability_list[comp_idx]
        upper_probability_list.append(upper_v) 
    mmi = np.max(np.stack(upper_probability_list) - np.stack(lower_probability_list), axis=0)
    uncertainty = {
        'EU': mmi,
    }

    return uncertainty

def min_max_entropy_calculation_binary(probs_lower, probs_upper):
    """
    Vectorized min/max entropy calculation for binary probs.

    Args:
        probs_lower, probs_upper: shape (N, 2)
    """
    if probs_lower.ndim != 2 or probs_lower.shape[1] != 2:
        raise ValueError(f"Expected shape (N, 2), but got {probs_lower.shape}")

    def H(p):
        return -(p * np.log2(p + eps) + (1 - p) * np.log2(1 - p + eps))

    # Take only the probability of the first class (index 0)
    p_lower = probs_lower[:, 0]
    p_upper = probs_upper[:, 0]

    # Entropies
    H_lower = H(p_lower)
    H_upper = H(p_upper)
    H_half  = H(0.5)   # scalar

    # Case mask: interval covers 0.5
    covers_half = (p_lower <= 0.5) & (0.5 <= p_upper)

    # Compute min and max entropies
    min_H = np.minimum(H_lower, H_upper)
    max_H = np.where(covers_half,
                     H_half,
                     np.maximum(H_lower, H_upper))

    return {
        'TU': max_H,           # Total Uncertainty
        'EU': max_H - min_H,   # Epistemic Uncertainty
        'AU': min_H            # Aleatoric Uncertainty
    }


