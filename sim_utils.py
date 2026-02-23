import jax
import os
import numpy as np
import netket as nk
from netket.operator.spin import sigmax, sigmaz
from scipy.sparse.linalg import eigsh
import jax.numpy as jnp
from flax import nnx
from matplotlib import pyplot as plt
import flax.linen as nn
import netket.nn as nknn
import pickle
import pandas as pd

def Create_IsingHamiltonianChain(hi,Gamma,J):
    N = hi.size
    H = sum([Gamma * sigmax(hi, i) for i in range(N)])
    H += sum([- J * sigmaz(hi, i) @ sigmaz(hi, (i +1) % N) for i in range(N)])
    return H

def Create_IsingHamiltonianGraph(hi,Gamma,V,graph):
    N= hi.size
    H = sum([Gamma * sigmax(hi, i) for i in range(N)])
    H += sum([V * sigmaz(hi, i) @ sigmaz(hi, j) for (i, j) in graph.edges()])
    return H

def run_exact_diagonalization(gamma_list, J, hi):
    exact_energies = []

    for g in gamma_list:
        H = Create_IsingHamiltonianChain(hi, g, J)
        H_sparse = H.to_sparse()
        vals, vecs = eigsh(H_sparse, k=1, which='SA')
        energy_gs = vals[0]
        exact_energies.append({
            "gamma": g,
            "mean": energy_gs,
            "error": np.nan,
            "variance": np.nan,
            "R_hat": np.nan,           
            "tau_corr": np.nan      
        })

    df_exact = pd.DataFrame(exact_energies)
    
    return df_exact


def parametrization_drive(J, gamma_list, model, hi, learning_rate, n_steps, n_samples, diag_shift, folder_path, operators=None):
    """
    Executes a series of Variational Monte Carlo (VMC) simulations for the 1D Transverse Field Ising Model.
    
    This function automates the phase diagram exploration by:
    1. Iterating over a range of transverse field values (Gamma).
    2. Optimizing a Variational State (e.g., NQS or Mean Field) for each point.
    3. Performing full statistical analysis of physical observables 'on the fly'.
    
    Args:
        J (float): Exchange interaction strength.
        gamma_list (array): Values of the transverse field to simulate.
        model: NetKet model architecture (Neural Network or Mean Field).
        hi: The Hilbert space of the system.
        learning_rate (float): Step size for the SGD optimizer.
        n_steps (int): Number of optimization iterations per Gamma.
        n_samples (int): Number of MC samples for expectation value estimation.
        diag_shift (float): Regularization for Stochastic Reconfiguration (SR).
        folder_path (str): Directory to store logs and optimized parameters.
        operators (dict, optional): Observables to measure. Example: {"Mz": op_mz, "Energy": None}.

    Returns:
        tuple: DataFrames containing [mean, error, variance, R_hat, tau_corr] for each operator.
    """
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    # Initialize storage for all statistical metrics
    results_storage = {}
    if operators is not None:
        results_storage = {name: [] for name in operators.keys()}

    for g in gamma_list:
        # 1. Hamiltonian Construction (Dynamic for each gamma)
        H = Create_IsingHamiltonianChain(hi, g, J)

        # 2. Variational State Setup
        sampler = nk.sampler.MetropolisLocal(hi)
        vstate = nk.vqs.MCState(sampler, model, n_samples=n_samples)
        vstate.init_parameters()

        # 3. Optimization using SR (Stochastic Reconfiguration)
        optimizer = nk.optimizer.Sgd(learning_rate=learning_rate)
        preconditioner = nk.optimizer.SR(diag_shift=diag_shift)
        gs = nk.driver.VMC(H, optimizer, variational_state=vstate, preconditioner=preconditioner)

        # 4. Logging Setup
        log_filename = f"log_gamma_{g:.3f}.json"
        log = nk.logging.JsonLog(os.path.join(folder_path, log_filename))

        print(f">>> Training at Gamma = {g:.3f}...")
        gs.run(n_iter=n_steps, out=log)

        # 5. Deep Statistical Measurement
        if operators is not None:
            for name, op in operators.items():
                # Re-build H for energy or use static operator
                actual_op = H if name.lower() == "energy" else op
                stats = vstate.expect(actual_op)
        
                results_storage[name].append({
                    "gamma": g,
                    "mean": stats.mean.real,
                    "error": stats.error_of_mean,
                    "variance": stats.variance,
                    "R_hat": stats.R_hat,           
                    "tau_corr": stats.tau_corr      
                })

        # 6. Parameter Serialization
        param_path = os.path.join(folder_path, f"vstate_gamma_{g:.3f}.mpack")
        with open(param_path, 'wb') as f:
            pickle.dump(vstate.parameters, f)

    print(f"\n[FINISH] Process complete. Files stored in: {folder_path}")

    if operators is not None:
        return tuple(pd.DataFrame(results_storage[name]) for name in operators.keys())


def parametrization_drive_graph(J, gamma_list, graph, model, hi, learning_rate, n_steps, n_samples, diag_shift, folder_path, operators=None):
    """
    Executes a series of Variational Monte Carlo (VMC) simulations for the 1D Transverse Field Ising Model.
    
    This function automates the phase diagram exploration by:
    1. Iterating over a range of transverse field values (Gamma).
    2. Optimizing a Variational State (e.g., NQS or Mean Field) for each point.
    3. Performing full statistical analysis of physical observables 'on the fly'.
    
    Args:
        J (float): Exchange interaction strength.
        gamma_list (array): Values of the transverse field to simulate.
        graph: NetKet graph object (e.g., nk.graph.Chain).
        model: NetKet model architecture (Neural Network or Mean Field).
        hi: The Hilbert space of the system.
        learning_rate (float): Step size for the SGD optimizer.
        n_steps (int): Number of optimization iterations per Gamma.
        n_samples (int): Number of MC samples for expectation value estimation.
        diag_shift (float): Regularization for Stochastic Reconfiguration (SR).
        folder_path (str): Directory to store logs and optimized parameters.
        operators (dict, optional): Observables to measure. Example: {"Mz": op_mz, "Energy": None}.

    Returns:
        tuple: DataFrames containing [mean, error, variance, R_hat, tau_corr] for each operator.
    """
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    # Initialize storage for all statistical metrics
    results_storage = {}
    if operators is not None:
        results_storage = {name: [] for name in operators.keys()}

    for g in gamma_list:
        # 1. Hamiltonian Construction (Dynamic for each gamma)
        H = Create_IsingHamiltonianGraph(hi, g, J, graph)

        # 2. Variational State Setup
        sampler = nk.sampler.MetropolisLocal(hi)
        vstate = nk.vqs.MCState(sampler, model, n_samples=n_samples)
        vstate.init_parameters()

        # 3. Optimization using SR (Stochastic Reconfiguration)
        optimizer = nk.optimizer.Sgd(learning_rate=learning_rate)
        preconditioner = nk.optimizer.SR(diag_shift=diag_shift)
        gs = nk.driver.VMC(H, optimizer, variational_state=vstate, preconditioner=preconditioner)


        log_filename = f"log_gamma_{g:.3f}.json"
        log = nk.logging.RuntimeLog()

        print(f">>> Training at Gamma = {g:.3f}...")
        gs.run(n_iter=n_steps)

        log_path = os.path.join(folder_path, log_filename)
        log.serialize(log_path)

        # 4. Deep Statistical Measurement
        if operators is not None:
            for name, op in operators.items():
                # Re-build H for energy or use static operator
                actual_op = H if name.lower() == "energy" else op
                stats = vstate.expect(actual_op)
        
                results_storage[name].append({
                    "gamma": g,
                    "mean": stats.mean.real,
                    "error": stats.error_of_mean,
                    "variance": stats.variance,
                    "R_hat": stats.R_hat,           
                    "tau_corr": stats.tau_corr      
                })

        # 5. Parameter Serialization
        param_path = os.path.join(folder_path, f"vstate_gamma_{g:.3f}.mpack")
        with open(param_path, 'wb') as f:
            pickle.dump(vstate.parameters, f)

    print(f"\n[FINISH] Process complete. Files stored in: {folder_path}")

    if operators is not None:
        return tuple(pd.DataFrame(results_storage[name]) for name in operators.keys())