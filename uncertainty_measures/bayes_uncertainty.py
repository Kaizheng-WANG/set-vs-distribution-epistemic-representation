import numpy as np
from tqdm import tqdm
from scipy.optimize import linprog

eps = 1e-12

####### classical entropy #######
def classical_entropy(full_probs):

    # shape of full_probs: (Ensembles, Samples, Classes)
    if len(full_probs.shape) != 3:
        raise ValueError(f"Expected shape (Ensembles, Samples, Classes), but got {full_probs.shape}")

    probs_mean = np.mean(full_probs, axis=0)

    # total uncertainty
    tu = -np.sum(probs_mean*np.log2(probs_mean + eps), axis=-1)

    # aleatoric uncertainty
    au = np.mean(-np.sum(full_probs*np.log2(full_probs + eps), axis=-1), axis=0)

    # epistemic uncertainty
    eu = tu - au

    uncertainty = dict()
    uncertainty['TU'] = tu
    uncertainty['EU'] = eu
    uncertainty['AU'] = au

    return uncertainty

####### modified entropy #######
def cross_entropy(p_pred, p_target):
    if len(p_pred.shape) != 2 or len(p_target.shape) != 2:
        raise ValueError(f"Expected shape (Samples, Classes), but got {p_pred.shape} and {p_target.shape}")
    
    return -np.sum(p_target * np.log2(p_pred + eps), axis=-1)  # shape: (Samples,)

def modified_entropy(full_probs):
    # full_probs shape: (Ensembles, Samples, Classes)
    if len(full_probs.shape) != 3:
        raise ValueError(f"Expected shape (Ensembles, Samples, Classes), but got {full_probs.shape}")

    # total uncertainty
    E, N, _ = full_probs.shape
    tu_total = np.zeros(N)  # accumulate per-sample TU

    # Iterate over all unequal pairs (i ≠ j)
    for i in range(E):
        for j in range(E):
            if i == j:
                continue
            p_pred = full_probs[j]  # shape: (N, C)
            p_target = full_probs[i]  # shape: (N, C)
            tu_total += cross_entropy(p_pred, p_target)  # shape: (N,)

    tu = tu_total / (E * (E - 1))  # shape: (N,)

    # aleatoric uncertainty
    au = np.mean(-np.sum(full_probs*np.log2(full_probs + eps), axis=-1), axis=0)

    # epistemic uncertainty
    eu = tu - au

    uncertainty = dict()
    uncertainty['TU'] = tu
    uncertainty['EU'] = eu
    uncertainty['AU'] = au

    return uncertainty

####### label wise variance #######
def label_wise_variance(full_probs):
    # full_probs shape: (Ensembles, Samples, Classes)
    if len(full_probs.shape) != 3:
        raise ValueError(f"Expected shape (Ensembles, Samples, Classes), but got {full_probs.shape}")
    
    # total uncertainty
    probs_mean = np.mean(full_probs, axis=0) # shape (N, C)
    tu = np.sum(probs_mean * (1.0-probs_mean), axis=1)

    # aleatoric uncertainty
    au = np.sum(np.mean(full_probs * (1.0-full_probs), axis=0), axis=1)

    # epistemic uncertainty
    eu = np.sum(np.mean(full_probs * (full_probs-probs_mean), axis=0), axis=1)

    uncertainty = dict()
    uncertainty['TU'] = tu
    uncertainty['EU'] = eu
    uncertainty['AU'] = au

    return uncertainty


####### wasserstein distance #######
def compute_eu_per_sample(full_probs_per_sample):
    """
    Compute EU via L1 minimization (exact, stable via LP).
    
    Args:
        full_probs_per_sample: np.ndarray of shape (E, C), probability vectors p_i
    
    Returns:
        EU: scalar, epistemic uncertainty
    """
    E, C = full_probs_per_sample.shape
    
    # Decision variables = [p*_c (C vars), t_{i,c} (E*C vars)]
    num_vars = C + E * C

    # Objective: minimize 0.5 * sum_{i,c} t_{i,c}
    c = np.zeros(num_vars)
    c[C:] = 0.5  # coefficients for t_{i,c}

    # Constraints
    A = []
    b = []

    # For each i,c:  t_{i,c} >= p_{i,c} - p*_c
    # Equivalent: -p*_c - t_{i,c} <= -p_{i,c}
    for i in range(E):
        for c_idx in range(C):
            row = np.zeros(num_vars)
            row[c_idx] = -1          # -p*_c
            row[C + i*C + c_idx] = -1  # -t_{i,c}
            A.append(row)
            b.append(-full_probs_per_sample[i, c_idx])

    # For each i,c:  t_{i,c} >= -(p_{i,c} - p*_c)
    # Equivalent: p*_c - t_{i,c} <= p_{i,c}
    for i in range(E):
        for c_idx in range(C):
            row = np.zeros(num_vars)
            row[c_idx] = 1
            row[C + i*C + c_idx] = -1
            A.append(row)
            b.append(full_probs_per_sample[i, c_idx])

    A = np.array(A)
    b = np.array(b)

    # Equality constraint: sum_c p*_c = 1
    A_eq = np.zeros((1, num_vars))
    A_eq[0, :C] = 1
    b_eq = np.array([1])

    # Bounds: p*_c >= 0, t_{i,c} >= 0
    bounds = [(0, 1)] * C + [(0, None)] * (E * C)

    # Solve LP
    res = linprog(c, A_ub=A, b_ub=b, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if not res.success:
        raise RuntimeError("LP optimization failed:", res.message)

    eu_per_sample = res.fun
    return eu_per_sample

def wasserstein_distance_binary(full_probs):
    if full_probs.ndim != 3 or full_probs.shape[-1] != 2:
        raise ValueError(f"Expected shape (Ensembles, Samples, Classes), but got {full_probs.shape}")
    
    # total uncertainty
    probs_mean = np.mean(full_probs, axis=0) # shape (N, C)
    tu = 1.0 - np.max(probs_mean, axis=1)

    # aleatoric uncertainty
    au = 1.0 - np.mean(np.max(full_probs, axis=-1), axis=0)

    # epistemic uncertainty
    full_probs_per_idx = full_probs[:, :, 0]
    prob_star = np.median(full_probs_per_idx, axis=0)
    eu = np.sum(np.abs(prob_star - full_probs_per_idx), axis=0)
    
    uncertainty = dict()
    uncertainty['TU'] = tu
    uncertainty['EU'] = eu
    uncertainty['AU'] = au

    return uncertainty


def wasserstein_distance(full_probs):
    # full_probs shape: (Ensembles, Samples, Classes)
    if len(full_probs.shape) != 3:
        raise ValueError(f"Expected shape (Ensembles, Samples, Classes), but got {full_probs.shape}")
    
    # total uncertainty
    probs_mean = np.mean(full_probs, axis=0) # shape (N, C)
    tu = 1.0 - np.max(probs_mean, axis=1)

    # aleatoric uncertainty
    au = 1.0 - np.mean(np.max(full_probs, axis=-1), axis=0)

    # epistemic uncertainty
    N = full_probs.shape[1]
    eu = list()

    # for i in tqdm(range(N)):
    for i in range(N):
        eu.append(compute_eu_per_sample(full_probs[:, i, :]))

    eu = np.array(eu)
    
    uncertainty = dict()
    uncertainty['TU'] = tu
    uncertainty['EU'] = eu
    uncertainty['AU'] = au

    return uncertainty
