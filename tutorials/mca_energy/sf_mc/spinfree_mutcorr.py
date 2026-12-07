import numpy as np
from itertools import product

def spin_free_mutual_correlation(ci, root=0):
    n_spatial = len(ci.mo_space.active_indices)
    ci_solver = ci.sub_solvers[0]

    gamma1 = ci_solver.make_rdm(root, order=1, spin_type="sf")
    gamma2 = ci_solver.make_rdm(root, order=2, spin_type="sf")

    cumulant = (
        gamma2
        - np.einsum("pr,qs->pqrs", gamma1, gamma1)
        + 0.5 * np.einsum("ps,qr->pqrs", gamma1, gamma1)
    )

    C_pqrs = 0.25*np.sum(cumulant**2)
    total_correlation=np.sum(C_pqrs)

    lambda_2_mat = cumulant**2

    M2 = ((np.einsum('pqqq->pq',cumulant))**2 
            + 0.5*(np.einsum('ppqq->pq', cumulant))**2 
            + 0.25*(np.einsum('pqpq->pq', cumulant)+ np.einsum('pqqp->pq', cumulant))**2 
            + (1/12)*(np.einsum('pqpq->pq', cumulant)- np.einsum('pqqp->pq', cumulant))**2 
            + (np.einsum('ppqp->pq', cumulant))**2
            )
    print(f"Lambda PQPQ: {np.einsum('pqpq->pq', cumulant)}")
    print(f"Lambda PQQP: {np.einsum('pqqp->pq', cumulant)}")
    
    print(f"Lambda^2 PQPQ: {np.einsum('pqpq->pq', lambda_2_mat)}")
    print(f"Lambda^2 PQQP: {np.einsum('pqqp->pq', lambda_2_mat)}")
    
    np.fill_diagonal(M2, 0)

    for p, q in product(range(n_spatial), repeat=2): 
        if q>p:
            print(f"mc_mat[{p},{q}] = {M2[p,q]}")
    
    return total_correlation, M2

def spin_dependent_mutual_correlation(ci, root=0):
    n_spatial = len(ci.mo_space.active_indices)
    ci_solver = ci.sub_solvers[0]

    pa, pb = ci_solver.make_rdm(root, order=1, spin_type="sd")

    from forte2.lib import cpp_helpers

    paa, pab, pbb = ci_solver.make_rdm(root, order=2, spin_type="sd")
    paa = cpp_helpers.packed_tensor4_to_tensor4(paa)
    pbb = cpp_helpers.packed_tensor4_to_tensor4(pbb)

    lambda_aa = paa - np.einsum("pr,qs->pqrs", pa, pa) + np.einsum("ps,qr->pqrs", pa, pa)
    lambda_ab = pab - np.einsum("pr,qs->pqrs", pa, pb)
    lambda_bb = pbb - np.einsum("pr,qs->pqrs", pb, pb) + np.einsum("ps,qr->pqrs", pb, pb)

    #Calculate Total Correlation   
    
    frob_aa = np.sum(lambda_aa**2)
    frob_ab = np.sum(lambda_ab**2)
    frob_bb = np.sum(lambda_bb**2)
    
    C_pqrs = (frob_aa + 4*frob_ab + frob_bb)*0.25
    total_correlation=(np.sum(C_pqrs))

    #Build the mutual correlation matrix
    lambda_2_mat = (lambda_aa**2 + 
                    lambda_ab**2 + 
                    np.transpose(lambda_ab, (1,0,2,3))**2 + 
                    np.transpose(lambda_ab, (0,1,3,2))**2 + 
                    np.transpose(lambda_ab, (1,0,3,2))**2 + 
                    lambda_bb**2
                    )   
    
    M2 = (np.einsum('pqqq->pq', lambda_2_mat) 
        + 0.5*np.einsum('ppqq->pq', lambda_2_mat) 
        + 0.5*np.einsum('pqpq->pq', lambda_2_mat) 
        + 0.5*np.einsum('pqqp->pq', lambda_2_mat) 
        + np.einsum('ppqp->pq', lambda_2_mat)
        )

    print(f"Lambda^2 PQPQ: {np.einsum('pqpq->pq', lambda_2_mat)}")
    print(f"Lambda^2 PQQP: {np.einsum('pqqp->pq', lambda_2_mat)}")
    
    np.fill_diagonal(M2, 0)
    
    for p, q in product(range(n_spatial), repeat=2): 
        if q>p:
            print(f"mc_mat[{p},{q}] = {M2[p,q]}")
        
    return total_correlation, M2  
