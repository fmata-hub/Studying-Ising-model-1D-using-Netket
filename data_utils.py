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

def load_vstate(file_path, model, hilbert_space, n_samples=512):
    """
    Reconstructs a Variational State (MCState) from a saved .mpack parameter file.

    Args:
        file_path (str):
            The full path to the .mpack file containing the model parameters.
            Example: "results/vstate_gamma_1.500.mpack"

        model (nk.models.*):
            The NetKet/Flax model architecture used during training.
            Note: This must be the exact same class (e.g., RBM, Jastrow, MF)
            with the same hyperparameters used during the saving process.

        hilbert_space (nk.hilbert.*):
            The Hilbert space object (e.g., nk.hilbert.Spin) defining the
            degrees of freedom and the size of the system (N).

        n_samples (int, optional):
            The number of Monte Carlo samples to be used for future evaluations.
            Defaults to 1024. You can increase this value during the loading
            phase to obtain more precise expectation values.

    Returns:
        nk.vqs.MCState:
            A fully initialized NetKet Variational State object containing
            the loaded parameters, ready for expectation value calculations.

    Raises:
        FileNotFoundError: If the provided file_path does not exist.
        ValueError: If the loaded parameters are incompatible with the model.
    """

    sampler = nk.sampler.MetropolisLocal(hilbert_space)

    vstate = nk.vqs.MCState(sampler, model, n_samples=n_samples)

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The parameter file was not found at: {file_path}")

    with open(file_path, 'rb') as f:
        loaded_parameters = pickle.load(f)

    vstate.parameters = loaded_parameters

    return vstate


def load_netket_json_log(log_path):
    """
    Load a NetKet JSON log file as a pandas DataFrame.

    Args:
        log_path (str): Path to the JSON log file.

    Returns:
        pd.DataFrame: DataFrame containing all logged quantities (e.g., Energy, Mz, etc.).
    """

    if not os.path.exists(log_path):
        raise FileNotFoundError(f"File not found: {log_path}")

    # NetKet JSON logs can be read with pandas directly
    df = pd.read_json(log_path)
    return df


def plot_magnetization_z(data_list, gamma_col="gamma", mean_col="mean", error_col="error"):
    """
    Plots the magnetization <Mz> as a function of gamma for multiple datasets.

    Args:
        data_list (list of tuples): Each tuple should be (df, label, color)
        gamma_col (str): Column name for gamma values.
        mean_col (str): Column name for <Mz> mean values.
        error_col (str): Column name for <Mz> error bars.

    Example:
    
    comparison_list = [
      (dataMz_NN, "NQS (NetKet)", "tab:blue"),
      (dataMz_MF, "Mean Field", "tab:red")
        ]
    plot_magnetization_z(comparison_list)
    
    """
    plt.figure(figsize=(8, 5))

    
    for df, label, color in data_list:
        gamma_list = df[gamma_col]
        mz_mean = df[mean_col]
        mz_std = df[error_col]

        plt.errorbar(
            gamma_list,
            abs(mz_mean),
            yerr=mz_std,
            fmt='o-',
            capsize=4,
            label=label,
            color=color
        )

    plt.title('1D Transverse Field Ising Model Comparison', fontsize=14)
    plt.xlabel(r'Transverse Field $\Gamma$', fontsize=12)
    plt.ylabel(r'Order Parameter $\langle M_z \rangle$', fontsize=12)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_magnetization_x(data_list, gamma_col="gamma", mean_col="mean", error_col="error"):
    """
    Plots the magnetization <Mz> as a function of gamma for multiple datasets.

    Args:
        data_list (list of tuples): Each tuple should be (df, label, color)
        gamma_col (str): Column name for gamma values.
        mean_col (str): Column name for <Mz> mean values.
        error_col (str): Column name for <Mz> error bars.

    Example:
    
    comparison_list = [
      (dataMx_NN, "NQS (NetKet)", "tab:blue"),
      (dataMx_MF, "Mean Field", "tab:red")
        ]
    plot_magnetization_x(comparison_list)
    
    """
    plt.figure(figsize=(8, 5))

    
    for df, label, color in data_list:
        gamma_list = df[gamma_col]
        mz_mean = df[mean_col]
        mz_std = df[error_col]

        plt.errorbar(
            gamma_list,
            abs(mz_mean),
            yerr=mz_std,
            fmt='o-',
            capsize=4,
            label=label,
            color=color
        )

    plt.title('1D Transverse Field Ising Model Comparison', fontsize=14)
    plt.xlabel(r'Transverse Field $\Gamma$', fontsize=12)
    plt.ylabel(r'Order Parameter $\langle m_x \rangle$', fontsize=12)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.show()

def plot_energy(data_list, gamma_col="gamma", mean_col="mean", error_col="error"):
    """
    Plots the magnetization <Mz> as a function of gamma for multiple datasets.

    Args:
        data_list (list of tuples): Each tuple should be (df, label, color)
        gamma_col (str): Column name for gamma values.
        mean_col (str): Column name for <Mz> mean values.
        error_col (str): Column name for <Mz> error bars.

    Example:
    
    comparison_list = [
      (dataE_NN, "NQS (NetKet)", "tab:blue"),
      (dataE_MF, "Mean Field", "tab:red")
        ]
    plot_energy(comparison_list)
    
    """
    plt.figure(figsize=(8, 5))

    
    for df, label, color in data_list:
        gamma_list = df[gamma_col]
        E_mean = df[mean_col]
        E_std = df[error_col]

        plt.errorbar(
            gamma_list,
            (E_mean),
            yerr=E_std,
            fmt='o-',
            capsize=4,
            label=label,
            color=color
        )

    plt.title('1D Transverse Field Ising Model Comparison', fontsize=14)
    plt.xlabel(r'Transverse Field $\Gamma$', fontsize=12)
    plt.ylabel(r'Order Parameter $\langle E \rangle$', fontsize=12)
    #plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.show()



def plot_vscore(data_list, gamma_col="gamma", vscore_col="vscore"):
    """
    Plots the magnetization <Mz> as a function of gamma for multiple datasets.

    Args:
        data_list (list of tuples): Each tuple should be (df, label, color)
        gamma_col (str): Column name for gamma values.
        mean_col (str): Column name for <Mz> mean values.
        error_col (str): Column name for <Mz> error bars.

    Example:
    
    comparison_list = [
      (dataE_NN, "NQS (NetKet)", "tab:blue"),
      (dataE_MF, "Mean Field", "tab:red")
        ]
    plot_Vscore(comparison_list)
    
    """
    plt.figure(figsize=(8, 5))

    
    for df, label, color in data_list:
        gamma_list = df[gamma_col]
        vscore = df[vscore_col]

        plt.plot(
        gamma_list, 
        vscore, 
        'o-',            
        label=label, 
        color=color, 
        markersize=5,
        linewidth=1.5
      )
    plt.title('1D Transverse Field Ising Model Comparison', fontsize=14)
    plt.xlabel(r'Transverse Field $\Gamma$', fontsize=12)
    plt.ylabel(r'V-Score', fontsize=12)
    #plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.show()



def plot_energy_evolution(data):
    plt.figure(figsize=(8, 5))

    plt.errorbar(
        data["Energy"].iters,
        data["Energy"].Mean,
        yerr=data["Energy"].Sigma,
        label="",
        capsize=3,
        fmt='-o'
    )

    plt.legend()
    plt.xlabel(r"Iterations")
    plt.ylabel(r"Energy $\langle \hat{H} \rangle$") # La 'r' es clave aquí
    plt.title("Convergence Monitor")
    plt.grid(True, alpha=0.3)
    plt.show()


def analysis_data(gamma_list, folder_path, model, hi, operators, n_samples=512, J=1.0):
    """
    Computes expectation values, handling dynamic Hamiltonians for Energy.
    """
    op_names = list(operators.keys())
    # If "Energy" is in operators, we will treat it specially
    storage = {name: [] for name in op_names}

    for g in gamma_list:
        vstate_filename = f"vstate_gamma_{g:.3f}.mpack"
        vstate_path = os.path.join(folder_path, vstate_filename)

        if not os.path.exists(vstate_path):
            continue

        vstate = load_vstate(vstate_path, model, hi, n_samples=n_samples)

        for name, op in operators.items():
            # SPECIAL CASE: If the operator is the Energy, rebuild H for current gamma
            if name.lower() == "energy":
                # We call your function to build the H specifically for this 'g'
                current_H = Create_IsingHamiltonianChain(hi, g, J)
                stats = vstate.expect(current_H)
            else:
                # Standard fixed operator (Mz, Mx, etc.)
                stats = vstate.expect(op)

            storage[name].append({
                "gamma": g,
                "mean": stats.mean.real,
                "error": stats.error_of_mean,
                "variance": stats.variance,
                "R_hat": stats.R_hat
            })

    return tuple(pd.DataFrame(storage[name]) for name in op_names)


def save_analysis(df, path):
    """
    Saves analysis DataFrame to disk.

    Args:
        df (pd.DataFrame): DataFrame to save.
        path (str): Path to save file (can be .csv or .pkl).
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        df.to_csv(path, index=False)
    elif ext in [".pkl", ".pickle"]:
        df.to_pickle(path)
    else:
        raise ValueError("Unsupported file extension. Use .csv or .pkl")


def load_analysis(path):
    """
    Loads an analysis DataFrame from disk.

    Args:
        path (str): Path to the saved DataFrame.

    Returns:
        pd.DataFrame
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    elif ext in [".pkl", ".pickle"]:
        return pd.read_pickle(path)
    else:
        raise ValueError("Unsupported file extension. Use .csv or .pkl")



def compute_vscore(df_E, N):
    """
    Calcula el V-score a partir de un DataFrame de resultados de energía.
    
    Args:
        df_E (pd.DataFrame): DataFrame que debe contener las columnas 'mean' y 'variance'.
        N (int): Número de sitios del sistema.
        
    Returns:
        pd.Series: Una serie con los valores del V-score para cada gamma.
    """
    # Aplicamos la fórmula: N * Var(H) / <H>^2
    # Usamos .abs() en el denominador por seguridad, aunque la energía al cuadrado siempre es positiva
    v_scores = N * df_E['variance'] / (df_E['mean']**2)
    
    return v_scores