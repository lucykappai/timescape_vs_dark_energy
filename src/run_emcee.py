_STATE={}
from multiprocess import Pool

import emcee
import numpy as np
import os
import importlib.util
from pathlib import Path

_root = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location(
    "des",
    _root / "data/DES/DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie-SN_Likelihood.py"
)
des = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(des)

import prep_data
import timescapy_interpolate as tsi
from timescapy import dl_to_dm, fv0_from_om0
from analysis import run_suffix


# -- param ordering (rather than theta list) ----------------------------------
def _param_order(model, cfg):
    """Returns a list of all the parameters to be fit for each model given a run configuration"""
    base = {
        'lcdm': ['h0', 'om0', 'ol0'],
        'wcdm':    ['h0', 'om0', 'w'],
        'w0wacdm': ['h0', 'om0', 'w0', 'wa'],
        'ts':      ['h0', 'om0' if cfg.get('tsParam') == 'om0' else 'fv0'],
    }[model]
    if cfg.get('fitSoundHor'): base = base + ['r_d']
    if cfg.get('fitDeltaM'): base = base + ['delta_m']
    # basically filter out one of the params if fixing it
    if cfg.get('fixH0') is not None: base = [n for n in base if n != 'h0']
    if cfg.get('fixRd') is not None: base = [n for n in base if n != 'r_d']
    if cfg.get('flatLcdm') and model == 'lcdm':
        base = [n for n in base if n != 'ol0']
    return base

def _unpack(theta, model):
    cfg = _STATE['cfg']
    p = dict(zip(_STATE['names'][model], theta))
    if cfg.get('fixH0') is not None: p['h0'] = cfg['fixH0']
    if cfg.get('fixRd') is not None: p['r_d'] = cfg['fixRd']
    if cfg.get('flatLcdm') and model == 'lcdm':
        p['ol0'] = 1.0 - p['om0']
    return p

# -- functions for likelihoods etc --------------------------------------------

def _mu_at(z, theta, model):
    s = _STATE
    p = _unpack(theta, model)
    cfg = s['cfg']
    if model == 'ts':
        if cfg.get('tsParam') == 'om0':
            fv0 = fv0_from_om0(p['om0']) # get fv0 from om0 
        else:
            fv0 = p['fv0']
        mu = dl_to_dm(s['ts_interp'].fast_dL(z, p['h0'], fv0))
    elif model == 'wcdm':
        mu = dl_to_dm(s['wcdm_interp'].fast_dL(z, p['h0'], p['om0'], p['w']))
    elif model == 'w0wacdm':
        mu = dl_to_dm(s['w0wacdm_interp'].fast_dL(z, p['h0'], p['om0'], p['w0'], p['wa']))
    else:  # lcdm
        mu = dl_to_dm(s['lcdm_interp'].fast_dL(z, p['h0'], p['om0'], p['ol0']))
    return mu

# -- DES likelihood ---------------------------------------------
def log_like_des(theta, model):
    s = _STATE
    p = _unpack(theta, model)
    cfg = s['cfg']

    mu = _mu_at(s['z_des'], theta, model)
    if mu is None:
        return -np.inf
    if cfg.get('fitDeltaM'):
        delta_m = p['delta_m']
        d = s['dm_des'] + delta_m - mu
        return -0.5 * float(d @ s['inv_cov_des'] @ d)
        # return float(des.cov_log_likelihood(mu, dm_des+delta_m, inv_cov_des))
    return float(des.cov_log_likelihood(mu, s['dm_des'], s['inv_cov_des']))

# -- SH0ES likelihood -------------------------------------------
def log_like_shoes(theta, model='lcdm'):
    s = _STATE
    mu = _mu_at(s['z_shoes'], theta, model)
    if mu is None:
        return -np.inf
    d = s['dm_shoes'] - mu
    return -0.5 * float(d @ s['inv_cov_shoes'] @ d)


# -- BAO likelihood (z_eff, diagonal chi2) ----------------------

# Set r_d from PLANCK
R_D_PLANCK = 147.38 # Table A1 of Planck 2018 Cosmological Parameters paper
# R_D_PLANCK = 135 #temp for testing

def log_like_bao(theta, model='lcdm'):
    s = _STATE
    p = _unpack(theta, model)
    cfg = s['cfg']

    if model == 'ts':
        if cfg.get('tsParam') == 'fv0':
            fv0 = p['fv0']
        else:
            fv0 = fv0_from_om0(p['om0'])
        dm_vals = s['ts_interp'].fast_dL(s['z_bao'], p['h0'], fv0) / (1 + s['z_bao'])
    elif model == 'wcdm':
        dm_vals = s['wcdm_interp'].fast_dL(s['z_bao'], p['h0'], p['om0'], p['w']) / (1 + s['z_bao'])
    elif model == 'w0wacdm':
        dm_vals = s['w0wacdm_interp'].fast_dL(s['z_bao'], p['h0'], p['om0'], p['w0'], p['wa']) / (1 + s['z_bao'])
    else:  # lcdm
        dm_vals = s['lcdm_interp'].fast_dL(s['z_bao'], p['h0'], p['om0'], p['ol0']) / (1 + s['z_bao'])
    
    #r_d fitting, or if not there, just take planck val
    r_d = p.get('r_d', R_D_PLANCK)
    if dm_vals is None:
        return -np.inf
    residuals = s['desi_DMrd'] - dm_vals / r_d
    return -0.5 * float(np.sum((residuals / s['desi_DMrd_err']) ** 2))

# -- Priors ----------------------------------------------------------------
PRIOR_H0  = (50.0,  90.0)
PRIOR_OM0 = (0.0,   1.0)
PRIOR_OL0 = (0.0,   1.5)
PRIOR_W   = (-3.0, -1.0/3.0)
PRIOR_W0  = (-3.0, -1.0/3.0)
PRIOR_WA  = (-3.0,  2.0)
PRIOR_RD  = (100.0, 180.0)

PRIOR_MAP = {
    'h0':      PRIOR_H0,
    'om0':     PRIOR_OM0,
    'ol0':     PRIOR_OL0,
    'w':       PRIOR_W,
    'w0':      PRIOR_W0,
    'wa':      PRIOR_WA,
    'r_d':     PRIOR_RD,
    'delta_m': (-0.2, 0.2),
    # wait until main run to add fv0 or om0 for ts 
}

def _lp_rd(theta, model):
    s = _STATE
    p = _unpack(theta, model)
    cfg = s['cfg']
    if cfg.get('fitSoundHor'):
        if not (PRIOR_RD[0] < p['r_d'] < PRIOR_RD[1]): return -np.inf
        return 0.0
    return 0.0

def _lp_delta_m(theta, model):
    s = _STATE
    p = _unpack(theta, model)
    cfg = s['cfg']
    if cfg.get('fitDeltaM'):
        if not (-0.2 < p['delta_m'] < 0.2):   # wide flat
            return -np.inf
        return 0.0
    return 0.0

def log_prior_lcdm(theta):
    s = _STATE
    model='lcdm'
    p = _unpack(theta, model='lcdm')
    cfg = s['cfg']
    if not (PRIOR_H0[0]  < p['h0']  < PRIOR_H0[1]):  return -np.inf
    if not (PRIOR_OM0[0] < p['om0'] < PRIOR_OM0[1]): return -np.inf
    if not cfg.get('flatLcdm'):
        if not (PRIOR_OL0[0] < p['ol0'] < PRIOR_OL0[1]): return -np.inf
    return _lp_delta_m(theta, model) + _lp_rd(theta, model)

def log_prior_wcdm(theta):
    s = _STATE
    model = 'wcdm'
    p = _unpack(theta, model='wcdm')
    cfg = s['cfg']
    if not (PRIOR_H0[0]  < p['h0']  < PRIOR_H0[1]):  return -np.inf
    if not (PRIOR_OM0[0] < p['om0'] < PRIOR_OM0[1]): return -np.inf
    if not (PRIOR_W[0]   < p['w']   < PRIOR_W[1]):   return -np.inf
    return _lp_delta_m(theta, model) + _lp_rd(theta, model)

def log_prior_w0wacdm(theta):
    s = _STATE
    model = 'w0wacdm'
    p = _unpack(theta, model='w0wacdm')
    cfg = s['cfg']
    if not (PRIOR_H0[0]  < p['h0']  < PRIOR_H0[1]):  return -np.inf
    if not (PRIOR_OM0[0] < p['om0'] < PRIOR_OM0[1]): return -np.inf
    if not (PRIOR_W0[0]  < p['w0']  < PRIOR_W0[1]):  return -np.inf
    if not (PRIOR_WA[0]  < p['wa']  < PRIOR_WA[1]):  return -np.inf
    return _lp_delta_m(theta, model) + _lp_rd(theta, model)

def log_prior_ts(theta):
    s = _STATE
    model='ts'
    p = _unpack(theta, model='ts')
    cfg = s['cfg']
    if cfg.get('tsParam') == 'om0':
        if not (PRIOR_OM0[0] < p['om0'] < PRIOR_OM0[1]): return -np.inf
    else:
        if not (PRIOR_FV0[0] < p['fv0'] < PRIOR_FV0[1]): return -np.inf
    if not (PRIOR_H0[0]  < p['h0']  < PRIOR_H0[1]):  return -np.inf
    return _lp_delta_m(theta, model) + _lp_rd(theta, model)

def _log_post(theta, model, log_prior_fn):
    s = _STATE
    lp = log_prior_fn(theta)
    if not np.isfinite(lp):
        return -np.inf
    ll = 0.0
    ds = s['datasets']
    if 'des' in ds: ll += log_like_des(theta, model)
    if 'shoes' in ds: ll += log_like_shoes(theta, model)
    if 'bao' in ds: ll += log_like_bao(theta, model)
    return ll

def log_posterior_lcdm(theta):
    return _log_post(theta, 'lcdm', log_prior_lcdm)
def log_posterior_wcdm(theta):
    return _log_post(theta, 'wcdm', log_prior_wcdm)
def log_posterior_w0wacdm(theta): 
    return _log_post(theta, 'w0wacdm', log_prior_w0wacdm)
def log_posterior_ts(theta):
    return _log_post(theta, 'ts', log_prior_ts)


def run_emcee(cfg):
    # -- run config related ------------------------------------------------------
    datasets = set(cfg.get('datasets', ('des', 'shoes', 'bao')))
    if datasets == {'bao'}:
        if (cfg.get('fixH0') is None) == (cfg.get('fixRd') is None):
            raise ValueError("BAO-only requires exactly one of fixH0 or fixRd")

    if cfg.get('tsParam') == 'fv0':
        global PRIOR_FV0
        if cfg.get('constrainedFv0', True):
            PRIOR_FV0 = (0.500,  0.799)   # (Dam et al. 2017 CMB + BAO upper bound)
        else:
            PRIOR_FV0 = (0.0001,  0.9999)   # allowed to vary over whole range
        PRIOR_MAP['fv0'] = PRIOR_FV0    
    else:
        global PRIOR_OM0
        if cfg.get('constrainedOm0', True):
            PRIOR_OM0 = (0.0, 1.0)   # NEED TO GET PRIOR
        else:
            PRIOR_OM0 = (0.0, 1.0)   # allowed to vary over whole range
        PRIOR_MAP['om0'] = PRIOR_OM0


    rng = np.random.default_rng(89)
    # -- get data ---------------------------------------------------------------

    z_des, dm_des, dm_err_des, inv_cov_des = prep_data.get_des_data(
        file_path='data/DES/DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie_HD.csv',
        cov_mat_path='data/DES/DES-SN5YR-main/4_DISTANCES_COVMAT/STAT+SYS.npz',
    )

    z_shoes, dm_shoes, dm_err_shoes, inv_cov_shoes = prep_data.get_sh0es_data(
        file_path='data/Pantheon+SH0ES/DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat',
        cov_mat_path='data/Pantheon+SH0ES/DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov',
        excludeDesFromShoes=cfg.get('excludeDesFromShoes', True)
    )

    # -- initial guess ∆m ---------------

    # placeholders — only overwritten (and only consumed) when fitDeltaM=True
    delta_m_init = 0.0
    delta_m_err  = 0.05

    if not {'des', 'shoes'}.issubset(datasets) and (cfg.get('fitDeltaM') == True):
        print("Cannot fit Delta-M without both supernovae datasets.")
        raise TypeError
    elif {'des', 'shoes'}.issubset(datasets) and (cfg.get('fitDeltaM') == True):
        # Weighted-mean pre-fit of DES / SH0ES offset in the z < 0.6 overlap region
        mask_overlap = z_des < 0.6
        shoes_interpolated = np.interp(z_des[mask_overlap], z_shoes, dm_shoes)

        residuals = shoes_interpolated - dm_des[mask_overlap]
        _w = 1.0 / dm_err_des[mask_overlap]**2

        delta_m_init = np.average(residuals, weights=_w)
        delta_m_err = 1.0 / np.sqrt(np.sum(_w))
    

    z_bao, desi_DMrd, desi_DMrd_err = prep_data.get_bao_data()

    # -- load interpolation tables -----------------------------------------------

    try:
        lcdm_interp, wcdm_interp, w0wacdm_interp, ts_interp = tsi.load_tables()
    except FileNotFoundError:
        print('Building interpolation tables (first run only)...')
        lcdm_interp    = tsi.lcdm_interpolator()
        wcdm_interp    = tsi.wcdm_interpolator()
        w0wacdm_interp = tsi.w0wacdm_interpolator()
        ts_interp      = tsi.ts_interpolator()
        tsi.save_tables(lcdm_interp, wcdm_interp, w0wacdm_interp, ts_interp)

    _STATE.clear()
    _STATE.update({
        'z_des': z_des, 'dm_des': dm_des, 'inv_cov_des': inv_cov_des,
        'z_shoes': z_shoes, 'dm_shoes': dm_shoes, 'inv_cov_shoes': inv_cov_shoes,
        'z_bao': z_bao, 'desi_DMrd': desi_DMrd, 'desi_DMrd_err': desi_DMrd_err,
        'lcdm_interp': lcdm_interp, 'wcdm_interp': wcdm_interp,
        'w0wacdm_interp': w0wacdm_interp, 'ts_interp': ts_interp,
        'cfg': cfg,'R_D_PLANCK': R_D_PLANCK,
        'names': {model: _param_order(model, cfg) for model in ('lcdm', 'wcdm', 'w0wacdm', 'ts')},
        'datasets': datasets,
    })

    # -- sanity check basic guesses at reasonable param values --------------------------

    _ref_defaults = {
        'h0': 70.0, 'om0': 0.3, 'ol0': 0.7,
        'w': -1.0, 'w0': -1.0, 'wa': 0.0,
        'fv0': 0.75, 'r_d': R_D_PLANCK, 'delta_m': delta_m_init,
    }
    ref_lcdm    = [_ref_defaults[n] for n in _param_order('lcdm', cfg)]
    ref_wcdm    = [_ref_defaults[n] for n in _param_order('wcdm', cfg)]
    ref_w0wacdm = [_ref_defaults[n] for n in _param_order('w0wacdm', cfg)]
    ref_ts      = [_ref_defaults[n] for n in _param_order('ts', cfg)]

    print("="*80)
    print("Sanity Check of Log Posteriors:")
    for name, ref, fn in [
        ('LCDM',      ref_lcdm,    log_posterior_lcdm),
        ('wCDM',      ref_wcdm,    log_posterior_wcdm),
        ('w0waCDM',   ref_w0wacdm, log_posterior_w0wacdm),
        ('Timescape', ref_ts,      log_posterior_ts),
    ]:
        lp = fn(ref)
        print(f'{name}: log_posterior = {lp:.2f}')
    print("="*80)

    # -- number of cores to use ----------------------------------------------------

    _multiprocess_arg = os.cpu_count() // 4 if cfg.get('quarterCores', False) else os.cpu_count()

    # -- LCDM emcee run ------------------------------------------------------------
    N_WALKERS = 64
    N_BURN    = 500
    N_STEPS   = 3000
    # N_BURN = 50
    # N_STEPS = 100
    # N_STEPS_WCDM = N_STEPS
    # N_STEPS_W0WA = N_STEPS
    # N_STEPS_TS = N_STEPS

    # parameters: h0, om0, ol0  [+ delta_m]
    if cfg.get('fixH0') is None:
        _centre_lcdm = [73.0, 0.3, 0.7]
        _scale_lcdm  = [3.0, 0.05, 0.05]
    else:
        _centre_lcdm = [0.3, 0.7]
        _scale_lcdm  = [0.05, 0.05]
    if cfg.get('flatLcdm'):
        _centre_lcdm = _centre_lcdm[:-1]   # drop ol0
        _scale_lcdm  = _scale_lcdm[:-1]
    _P0_C_LCDM = np.array(_centre_lcdm)
    _P0_S_LCDM = np.array(_scale_lcdm)

    if cfg.get('fitSoundHor') and cfg.get('fixRd') is None:
        _P0_C_LCDM = np.append(_P0_C_LCDM, R_D_PLANCK)
        _P0_S_LCDM = np.append(_P0_S_LCDM, 5.0)
    if cfg.get('fitDeltaM'):
        _P0_C_LCDM = np.append(_P0_C_LCDM, delta_m_init)
        _P0_S_LCDM = np.append(_P0_S_LCDM, delta_m_err)

    N_DIM_LCDM = len(_P0_C_LCDM)

    assert _P0_C_LCDM.shape[0] == len(_param_order('lcdm', cfg)), \
    f"LCDM init vector length mismatch: {_P0_C_LCDM.shape[0]} vs {len(_param_order('lcdm', cfg))}"

    p0 = _P0_C_LCDM + _P0_S_LCDM * rng.standard_normal((N_WALKERS, N_DIM_LCDM))

    names_lcdm = _param_order('lcdm', cfg)
    for i, n in enumerate(names_lcdm):
        if n in PRIOR_MAP:
            p0[:, i] = np.clip(p0[:, i], *PRIOR_MAP[n])

    print(f'LCDM: {N_DIM_LCDM} params per walker')

    with Pool(_multiprocess_arg) as pool:
        sampler_lcdm = emcee.EnsembleSampler(N_WALKERS, N_DIM_LCDM,
            log_posterior_lcdm, pool=pool,
            backend=emcee.backends.HDFBackend("chains/emcee/lcdm/" + run_suffix(cfg) + ".h5")
        )
        state = sampler_lcdm.run_mcmc(p0, N_BURN, progress='notebook')
        sampler_lcdm.reset()
        sampler_lcdm.run_mcmc(state, N_STEPS, progress='notebook')
    print('LCDM done.')


    # -- wCDM emcee run ------------------------------------------------------------
    N_STEPS_WCDM = 4000

    # Base parameters: h0, om0, w  [+ delta_m]
    if cfg.get('fixH0') is None:
        _P0_C_WCDM = np.array([70.0, 0.3, -1.0])
        _P0_S_WCDM = np.array([ 2.0, 0.05, 0.1])
    else: 
        _P0_C_WCDM = np.array([0.3, -1.0])
        _P0_S_WCDM = np.array([0.05, 0.1])

    if cfg.get('fitSoundHor') and cfg.get('fixRd') is None:
        _P0_C_WCDM = np.append(_P0_C_WCDM, R_D_PLANCK)
        _P0_S_WCDM = np.append(_P0_S_WCDM, 5.0)
    if cfg.get('fitDeltaM'):
        _P0_C_WCDM = np.append(_P0_C_WCDM, delta_m_init)
        _P0_S_WCDM = np.append(_P0_S_WCDM, delta_m_err)

    N_DIM_WCDM = len(_P0_C_WCDM)
    p0 = _P0_C_WCDM + _P0_S_WCDM * rng.standard_normal((N_WALKERS, N_DIM_WCDM))
    names_wcdm = _param_order('wcdm', cfg)
    for i, n in enumerate(names_wcdm):
        if n in PRIOR_MAP:
            p0[:, i] = np.clip(p0[:, i], *PRIOR_MAP[n])

    print(f'wCDM: {N_DIM_WCDM} params per walker')

    with Pool(_multiprocess_arg) as pool:
        sampler_wcdm = emcee.EnsembleSampler(N_WALKERS, N_DIM_WCDM,
            log_posterior_wcdm, pool=pool,
            backend=emcee.backends.HDFBackend("chains/emcee/wcdm/" + run_suffix(cfg) + ".h5")
        )
        state = sampler_wcdm.run_mcmc(p0, N_BURN, progress='notebook')
        sampler_wcdm.reset()
        sampler_wcdm.run_mcmc(state, N_STEPS_WCDM, progress='notebook')
    print('wCDM done.')


    # -- w0waCDM emcee run ------------------------------------------------------------
    N_STEPS_W0WA = 9000

    # Base parameters: h0, om0, w0, wa  [+ delta_m]
    if cfg.get('fixH0') is None:
        _P0_C_W0WA = np.array([70.0, 0.3, -1.0,  0.0])
        _P0_S_W0WA = np.array([ 2.0, 0.05, 0.15, 0.2])
    else: 
        _P0_C_W0WA = np.array([0.3, -1.0,  0.0])
        _P0_S_W0WA = np.array([0.05, 0.15, 0.2])

    if cfg.get('fitSoundHor') and cfg.get('fixRd') is None:
        _P0_C_W0WA = np.append(_P0_C_W0WA, R_D_PLANCK)
        _P0_S_W0WA = np.append(_P0_S_W0WA, 5.0)
    if cfg.get('fitDeltaM'):
        _P0_C_W0WA = np.append(_P0_C_W0WA, delta_m_init)
        _P0_S_W0WA = np.append(_P0_S_W0WA, delta_m_err)

    N_DIM_W0WA = len(_P0_C_W0WA)
    p0 = _P0_C_W0WA + _P0_S_W0WA * rng.standard_normal((N_WALKERS, N_DIM_W0WA))
    
    names_w0wacdm = _param_order('w0wacdm', cfg)
    for i, n in enumerate(names_w0wacdm):
        if n in PRIOR_MAP:
            p0[:, i] = np.clip(p0[:, i], *PRIOR_MAP[n])

    print(f'w0waCDM: {N_DIM_W0WA} params per walker')

    with Pool(_multiprocess_arg) as pool:
        sampler_w0wacdm = emcee.EnsembleSampler(N_WALKERS, N_DIM_W0WA,
            log_posterior_w0wacdm, pool=pool,
            backend=emcee.backends.HDFBackend("chains/emcee/w0wacdm/" + run_suffix(cfg) + ".h5")
        )
        state = sampler_w0wacdm.run_mcmc(p0, N_BURN, progress='notebook')
        sampler_w0wacdm.reset()
        sampler_w0wacdm.run_mcmc(state, N_STEPS_W0WA, progress='notebook')
    print('w0waCDM done.')

    # -- Timescape emcee run ------------------------------------------------------------
    N_STEPS_TS = 2000

    # Base parameters: h0, fv0  [+ r_d, delta_m]
    if cfg.get('tsParam') == 'fv0':
        if cfg.get('fixH0') is None:
            _P0_C_TS = np.array([61.7, 0.737])
            _P0_S_TS = np.array([ 5.0, 0.05])
        else: 
            _P0_C_TS = np.array([0.737])
            _P0_S_TS = np.array([0.05])
    else:
        if cfg.get('fixH0') is None:
            _P0_C_TS = np.array([61.7, 0.3]) # ROUGH GUESSES FOR OM0
            _P0_S_TS = np.array([ 5.0, 0.2])
        else: 
            _P0_C_TS = np.array([0.3]) # ROUGH GUESSES FOR OM0
            _P0_S_TS = np.array([0.2])

    if cfg.get('fitSoundHor') and cfg.get('fixRd') is None:
        _P0_C_TS = np.append(_P0_C_TS, R_D_PLANCK)
        _P0_S_TS = np.append(_P0_S_TS, 5.0)
    if cfg.get('fitDeltaM'):
        _P0_C_TS = np.append(_P0_C_TS, delta_m_init)
        _P0_S_TS = np.append(_P0_S_TS, delta_m_err)

    N_DIM_TS = len(_P0_C_TS)
    p0 = _P0_C_TS + _P0_S_TS * rng.standard_normal((N_WALKERS, N_DIM_TS))
    # p0[:, 0] = np.clip(p0[:, 0], *PRIOR_H0)
    # if cfg.get('tsParam') == 'fv0':
    #     p0[:, 1] = np.clip(p0[:, 1], *PRIOR_FV0)
    # else:
    #     p0[:, 1] = np.clip(p0[:, 1], *PRIOR_OM0)

    names_ts = _param_order('ts', cfg)
    for i, n in enumerate(names_ts):
        if n in PRIOR_MAP:
            p0[:, i] = np.clip(p0[:, i], *PRIOR_MAP[n])

    print(f'Timescape: {N_DIM_TS} params per walker')

    with Pool(_multiprocess_arg) as pool:
        sampler_ts = emcee.EnsembleSampler(N_WALKERS, N_DIM_TS,
            log_posterior_ts, pool=pool,
            backend=emcee.backends.HDFBackend("chains/emcee/ts/" + run_suffix(cfg) + ".h5")
        )
        state = sampler_ts.run_mcmc(p0, N_BURN, progress='notebook')
        sampler_ts.reset()
        sampler_ts.run_mcmc(state, N_STEPS_TS, progress='notebook')
    print('Timescape done.')

    # -- send out samplers --------------------------------------------------------------
    samplers = {
        'lcdm':    sampler_lcdm,
        'wcdm':    sampler_wcdm,
        'w0wacdm': sampler_w0wacdm,
        'ts':      sampler_ts,
    }

    return samplers, _mu_at, log_like_bao, log_like_des
