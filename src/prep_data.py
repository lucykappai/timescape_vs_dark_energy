import numpy as np
import pandas as pd


def get_des_data(
        file_path='data/DES/DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie_HD.csv',
        cov_mat_path='data/DES/DES-SN5YR-main/4_DISTANCES_COVMAT/STAT+SYS.npz',
        ):
    cols_des = list(pd.read_csv(file_path, sep=r"\s+", header=8))
    sne_des = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=8,
        usecols=[c for c in cols_des if c != "VARNAMES:"],
    )
    z_des = sne_des["zHD"].values
    dm_des = sne_des["MU"].values
    dm_err_des = sne_des["MUERR"].values
    print(f"DES: {len(z_des)} SNe")

    _d = np.load(cov_mat_path)
    _n = int(_d["nsn"][0])
    inv_cov_des = np.zeros((_n, _n), dtype=np.float64)
    inv_cov_des[np.triu_indices(_n)] = _d["cov"]
    _il = np.tril_indices(_n, -1)
    inv_cov_des[_il] = inv_cov_des.T[_il]
    print(f"DES inv-cov: {inv_cov_des.shape}")

    return z_des, dm_des, dm_err_des, inv_cov_des


def get_sh0es_data(
        file_path='data/Pantheon+SH0ES/DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat',
        cov_mat_path='data/Pantheon+SH0ES/DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov',
        excludeDesFromShoes: bool = True):
    cols_sh = list(pd.read_csv(file_path, sep=r"\s+", header=0))
    sne_sh = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=0,
        usecols=[c for c in cols_sh if c != "VARNAMES:"],
    )
    z_shoes = sne_sh["zHD"].values
    dm_shoes = sne_sh["MU_SH0ES"].values
    dm_err_shoes = sne_sh["MU_SH0ES_ERR_DIAG"].values
    print(f"SH0ES: {len(z_shoes)} SNe")

    with open(cov_mat_path, "r") as f:
        _n_shoes = int(f.readline())
        cov_shoes_raw = np.array(f.read().split(), dtype=float).reshape(
            _n_shoes, _n_shoes
        )

    idsurvey = sne_sh["IDSURVEY"].values

    if excludeDesFromShoes:
        # des sne have id 10
        keep = (idsurvey != 10)
        cov_shoes_raw = cov_shoes_raw[keep][:, keep]
        z_shoes = z_shoes[keep]
        dm_shoes = dm_shoes[keep]
        dm_err_shoes = dm_err_shoes[keep]
        _n_shoes = len(z_shoes)
        print(f"SH0ES: {_n_shoes} SNe after DES exclusion")

    inv_cov_shoes = np.linalg.inv(cov_shoes_raw)
    print(f"SH0ES inv-cov: {inv_cov_shoes.shape}")

    return z_shoes, dm_shoes, dm_err_shoes, inv_cov_shoes


def get_bao_data():
    # Table IV, Alves et al. 2025 -- evaluated at 5 effective redshifts
    #                 lrg1    lrg2    lrg3    elg2    lya
    z_baos = np.array([0.510, 0.706, 0.922, 1.321, 2.330])
    desi_DMrd = np.array([13.588, 17.351, 21.648, 27.601, 38.988])
    desi_DMrd_err = np.array([0.167, 0.177, 0.178, 0.318, 0.531])
    print(f"BAO: {len(z_baos)} tracers at z_eff = {z_baos}")

    return z_baos, desi_DMrd, desi_DMrd_err
