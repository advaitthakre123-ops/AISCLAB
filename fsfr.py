import numpy as np

# --------- FUZZY SET OPERATIONS (EDIT MEMBERSHIPS AS NEEDED) ---------
# TODO: replace with question-specific fuzzy sets over a universe
S = {
    'clear': 0.9,
    'hazy': 0.7,
    'cloudy': 0.3,
    'rainy': 0.1,
    'stormy': 0.0
}

R = {
    'clear': 0.1,
    'hazy': 0.4,
    'cloudy': 0.7,
    'rainy': 0.9,
    'stormy': 1.0
}

# basic fuzzy operations
S_union_R = {x: round(max(S[x], R[x]), 3) for x in S}          # S ∪ R
S_intersect_R = {x: round(min(S[x], R[x]), 3) for x in S}      # S ∩ R

S_comp = {x: round(1 - S[x], 3) for x in S}                    # complement of S
R_comp = {x: round(1 - R[x], 3) for x in R}                    # complement of R

Scomp_union_Rcomp = {x: round(max(S_comp[x], R_comp[x]), 3) for x in S}
Scomp_intersect_Rcomp = {x: round(min(S_comp[x], R_comp[x]), 3) for x in S}

R_minus_S = {x: round(min(R[x], 1 - S[x]), 3) for x in S}      # R \ S
S_minus_R = {x: round(min(S[x], 1 - R[x]), 3) for x in S}      # S \ R

# TODO: keep/remove prints as required in exam
print("S ∪ R =", S_union_R)
print("S ∩ R =", S_intersect_R)
print("S̅ =", S_comp)
print("R̅ =", R_comp)
print("S̅ ∪ R̅ =", Scomp_union_Rcomp)
print("S̅ ∩ R̅ =", Scomp_intersect_Rcomp)
print("R - S =", R_minus_S)
print("S - R =", S_minus_R)


# --------- FUZZY RELATION COMPOSITION (MAX–MIN & MAX–PRODUCT) ---------
# TODO: replace R1, R2 with problem-specific fuzzy relation matrices
R1 = np.array([
    [0.8, 0.6, 0.4],
    [0.7, 0.9, 0.5],
    [0.5, 0.7, 0.8]
])

R2 = np.array([
    [0.9, 0.6, 0.3],
    [0.5, 0.8, 0.7],
    [0.4, 0.6, 0.9]
])

# initialize result matrices for compositions
max_min = np.zeros((R1.shape[0], R2.shape[1]))   # for max–min composition
max_prod = np.zeros((R1.shape[0], R2.shape[1]))  # for max–product composition

for i in range(R1.shape[0]):          # rows of R1
    for j in range(R2.shape[1]):      # columns of R2
        # max over k of min(R1[i,k], R2[k,j])
        max_min[i, j] = np.max(np.minimum(R1[i, :], R2[:, j]))

        # max over k of (R1[i,k] * R2[k,j])
        max_prod[i, j] = np.max(R1[i, :] * R2[:, j])

print("Max–Min Composition:\n", np.round(max_min, 3))
print("Max–Product Composition:\n", np.round(max_prod, 3))
