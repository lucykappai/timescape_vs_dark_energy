_STATE={}
# from os import
from multiprocess import Pool

from nautilus import Prior, Sampler
import numpy as np
import importlib.util
from pathlib import Path

_root = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location(
    "des",
    _root / "data/DES/DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie-SN_Likelihood.py"
)
des = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(des)

from analysis import run_suffix
import prep_data
import timescapy_interpolate as tsi
from timescapy import dl_to_dm, fv0_from_om0

# safekeeping bool input for extra fitting for when making notebook!
# fitDeltaM = input('Fit for ∆m DES SNe offset? (y/n): ').lower().startswith('y')
# fitTsSoundHor = input('Fit for r_d for Timescape offset? (y/n): ').lower().startswith('y')

# -- Likelihoods and priors -------------------------------------------------------------
def _mu_at(z, params, model):
    s=_STATE
    cfg = s['cfg']
    if model == 'ts':
        if cfg.get('tsParam') == 'om0':
            return dl_to_dm(s['ts_interp'].fast_dL(z, params['h0'], fv0_from_om0(params['om0'])))
        else:
            return dl_to_dm(s['ts_interp'].fast_dL(z, params['h0'], params['fv0']))
    elif model == 'wcdm':
        return dl_to_dm(s['wcdm_interp'].fast_dL(z, params['h0'], params['om0'], params['w']))
    elif model == 'w0wacdm':
        return dl_to_dm(s['w0wacdm_interp'].fast_dL(z, params['h0'], params['om0'], params['w0'], params['wa']))
    else:
        return dl_to_dm(s['lcdm_interp'].fast_dL(z, params['h0'], params['om0'], params['ol0']))

# -- DES likelihood -----------------------------------------------------------
def log_like_des(params, model):
    s=_STATE
    cfg = s['cfg']
    mu = _mu_at(s['z_des'], params, model)
    if mu is None:
        return -np.inf
    if cfg.get('fitDeltaM'):
        d = s['dm_des'] + params['delta_m'] - mu
        return -0.5 * float(d @ s['inv_cov_des'] @ d)
    return float(des.cov_log_likelihood(mu, s['dm_des'], s['inv_cov_des']))

# -- SH0ES likelihood ---------------------------------------------------------
def log_like_shoes(params, model):
    s=_STATE
    mu = _mu_at(s['z_shoes'], params, model)
    if mu is None:
        return -np.inf
    d = s['dm_shoes'] - mu
    return -0.5 * float(d @ s['inv_cov_shoes'] @ d)

# -- BAO likelihood ----------------------------------------------------------
R_D_PLANCK = 147.38 # Table A1 of Planck 2018 Cosmological Parameters paper
def log_like_bao(params, model):
    s=_STATE
    cfg = s['cfg']
    r_d = R_D_PLANCK
    # Compute DL at BAO redshifts via each model's interpolator
    if model == 'ts':
        if cfg.get('tsParam') == 'fv0':
            dL_bao = s['ts_interp'].fast_dL(s['z_bao'], params['h0'], params['fv0'])
        else:
            fv0 = fv0_from_om0(params['om0'])
            dL_bao = s['ts_interp'].fast_dL(s['z_bao'], params['h0'], fv0)
    elif model == 'wcdm':
        dL_bao = s['wcdm_interp'].fast_dL(s['z_bao'], params['h0'], params['om0'], params['w'])
    elif model == 'w0wacdm':
        dL_bao = s['w0wacdm_interp'].fast_dL(s['z_bao'], params['h0'], params['om0'],params['w0'], params['wa'])
    else:
        dL_bao = s['lcdm_interp'].fast_dL(s['z_bao'], params['h0'], params['om0'], params['ol0'])
    if cfg.get('fitSoundHor'):
        r_d = params['r_d']

    dm_vals   = dL_bao / (1 + s['z_bao'])   # DM = dL / (1+z)
    if dm_vals is None:
        return -np.inf
    
    residuals = s['desi_DMrd'] - dm_vals / r_d
    return -0.5 * float(np.sum((residuals / s['desi_DMrd_err']) ** 2))

# -- Joint log-likelihood -----------------------------------------------------
def _log_post(params, model):
    ds = _STATE['cfg'].get('datasets', ('des','shoes','bao'))
    ll = 0.0 
    if 'des' in ds: 
        ll += log_like_des(params, model)
    if 'shoes' in ds:
        ll += log_like_shoes(params, model)
    if 'bao' in ds: 
        ll += log_like_bao(params, model)
    return ll

# -- Priors -------------------------------------------------------------------
def _deltam_dist():
    return (-0.2, 0.2)

def build_priors():
    s=_STATE
    cfg = s['cfg']
    priors = {}

    # LCDM: H0, om0, ol0  [+ Δm]
    p = Prior()
    if cfg.get('fixH0') is None:
        p.add_parameter('h0',  dist=(50.0, 90.0))
    p.add_parameter('om0', dist=(0.0,  1.0))
    if not cfg.get('flatLcdm'):
        p.add_parameter('ol0', dist=(0.0,  1.5))
    if cfg.get('fitSoundHor') and cfg.get('fixRd') is None:
        p.add_parameter('r_d', dist=(100.0, 180.0))
    if cfg.get('fitDeltaM'):
        p.add_parameter('delta_m', dist=_deltam_dist())

    priors['lcdm'] = p

    # wCDM: H0, om0, w [+ Δm]
    p = Prior()
    if cfg.get('fixH0') is None: 
        p.add_parameter('h0',  dist=(50.0,  90.0))
    p.add_parameter('om0', dist=(0.0,   1.0))
    p.add_parameter('w',   dist=(-3.0, -1.0/3.0))
    if cfg.get('fitSoundHor') and cfg.get('fixRd') is None:
        p.add_parameter('r_d', dist=(100.0, 180.0))
    if cfg.get('fitDeltaM'):
        p.add_parameter('delta_m', dist=_deltam_dist())
    priors['wcdm'] = p

    # w0waCDM: H0, om0, w0, wa [+ Δm]
    # n_live=1000 recommended (banana-shaped posterior)
    p = Prior()
    if cfg.get('fixH0') is None: 
        p.add_parameter('h0',  dist=(50.0,  90.0))
    p.add_parameter('om0', dist=(0.0,   1.0))
    p.add_parameter('w0',  dist=(-3.0,  -1.0/3.0))
    p.add_parameter('wa',  dist=(-3.0,  2.0))
    if cfg.get('fitSoundHor') and cfg.get('fixRd') is None:
        p.add_parameter('r_d', dist=(100.0, 180.0))
    if cfg.get('fitDeltaM'):
        p.add_parameter('delta_m', dist=_deltam_dist())
    priors['w0wacdm'] = p

    # Timescape: H0, fv0, r_d  [+ Δm]
    p = Prior()
    if cfg.get('fixH0') is None:     
        p.add_parameter('h0',  dist=(50.0,    90.0))
    if cfg.get('tsParam') == 'om0':
        if cfg.get('constrainedOm0'):
            p.add_parameter('om0', dist=(0.0, 1.0))  # NOTE TO SELF: NEED TO FIND REASONABLE PRIOR
        else:
            p.add_parameter('om0', dist=(0.0, 1.0))

    else:
        if cfg.get('constrainedFv0', True):
            p.add_parameter('fv0', dist=(0.500, 0.799))  # truncated at 0.799
        else:
            p.add_parameter('fv0', dist=(0.0001, 0.9999))  # allowed to go over whole range
    if cfg.get('fitSoundHor') and cfg.get('fixRd') is None:
        p.add_parameter('r_d', dist=(100.0, 180.0))
    if cfg.get('fitDeltaM'):
        p.add_parameter('delta_m', dist=_deltam_dist())
    priors['ts'] = p

    return priors

def _inject_fixed(params, model=None):
    cfg = _STATE['cfg']
    if cfg.get('fixH0') is not None: params = {**params, 'h0':  cfg['fixH0']}
    if cfg.get('fixRd') is not None: params = {**params, 'r_d': cfg['fixRd']}
    if cfg.get('flatLcdm') and model == 'lcdm':
        params = {**params, 'ol0': 1.0 - params['om0']}
    return params

def _ll_lcdm(params):
    return _log_post(_inject_fixed(params, 'lcdm'), 'lcdm')
def _ll_wcdm(params):
    return _log_post(_inject_fixed(params, 'wcdm'), 'wcdm')
def _ll_w0wacdm(params):
    return _log_post(_inject_fixed(params, 'w0wacdm'), 'w0wacdm')
def _ll_ts(params):
    return _log_post(_inject_fixed(params, 'ts'), 'ts')

def run_nautilus(cfg):
    rng = np.random.default_rng(89)
    # -- get data ---------------------------------------------------------------
    datasets = set(cfg.get('datasets', ('des', 'shoes', 'bao')))
    if datasets == {'bao'}:
        if (cfg.get('fixH0') is None) == (cfg.get('fixRd') is None):
            raise ValueError("BAO-only requires exactly one of fixH0 or fixRd")

    z_des, dm_des, dm_err_des, inv_cov_des = prep_data.get_des_data(
        file_path='data/DES/DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie_HD.csv',
        cov_mat_path='data/DES/DES-SN5YR-main/4_DISTANCES_COVMAT/STAT+SYS.npz',
    )

    z_shoes, dm_shoes, dm_err_shoes, inv_cov_shoes = prep_data.get_sh0es_data(
        file_path='data/Pantheon+SH0ES/DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat',
        cov_mat_path='data/Pantheon+SH0ES/DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov',
        excludeDesFromShoes=cfg.get('excludeDesFromShoes', True),
    )

    # -- initial guess ∆m ---------------
    #

    # placeholders — only overwritten (and only consumed) when fitDeltaM=True
    delta_m_init = 0.0
    delta_m_err  = 0.05

    # Weighted-mean pre-fit of DES / SH0ES offset in the z < 0.6 overlap region
    mask_overlap = z_des < 0.6
    shoes_interpolated = np.interp(z_des[mask_overlap], z_shoes, dm_shoes)

    residuals = shoes_interpolated - dm_des[mask_overlap]
    _w = 1.0 / dm_err_des[mask_overlap]**2

    delta_m_init = np.average(residuals, weights=_w)
    delta_m_err = 1.0 / np.sqrt(np.sum(_w))
    # delta_m_err = max(0.03, delta_m_err*10)
    # print(f'DES delta_m = {delta_m_init:.4f} +/- {delta_m_err:.4f}')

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
        'cfg': cfg,
        'R_D_PLANCK': R_D_PLANCK,
    })

    suf = run_suffix(cfg)

    priors = build_priors()
    for tag, p in priors.items():
        n = len(p.keys)
        print(f'{tag:>8}: {n} params  {p.keys}')

    # verify likelihoods return finite values at some ref params
    ref_params = {
        'lcdm': {'h0': 70.0, 'om0': 0.3, 'ol0': 0.7},
        'wcdm': {'h0': 70.0, 'om0': 0.3, 'w':  -1.0},
        'w0wacdm': {'h0': 70.0, 'om0': 0.3, 'w0': -1.0, 'wa': 0.0},
        # 'ts': {'h0': 72.3, 'fv0': 0.787}
    }

    if cfg.get('tsParam') == 'om0':
        ref_params['ts'] = {'h0': 72.3, 'om0': 0.3}
    else:
        ref_params['ts'] = {'h0': 72.3, 'fv0': 0.787}

    if cfg.get('fitDeltaM'):
        for params in ref_params.values():
            params['delta_m'] = delta_m_init

    if cfg.get('fitSoundHor'):
        for params in ref_params.values():
            params['r_d'] = R_D_PLANCK

    for tag, params in ref_params.items():
        ll = _log_post(params, tag)
        print(f'{tag:>8}: log L = {ll:.2f}')

    with Pool() as pool:
        # -- LCDM Nautilus Run --------------------------------------------------------
        sampler_lcdm = Sampler(
            prior=priors['lcdm'],
            likelihood=_ll_lcdm,
            n_live=500,
            filepath=f'chains/nautilus/lcdm/{suf}.hdf5',
            pool=pool,
        )
        sampler_lcdm.run(verbose=True)
        print(f'\nLCDM  log Z = {sampler_lcdm.log_z:.3f}')

        # -- wCDM Nautilus Run --------------------------------------------------------
        sampler_wcdm = Sampler(
            prior=priors['wcdm'],
            likelihood=_ll_wcdm,
            n_live=500,
            filepath=f'chains/nautilus/wcdm/{suf}.hdf5',
            pool=pool,
        )
        sampler_wcdm.run(verbose=True)
        print(f'\nwCDM  log Z = {sampler_wcdm.log_z:.3f}')

        # -- w0waCDM Nautilus Run --------------------------------------------------------
        sampler_w0wacdm = Sampler(
            prior=priors['w0wacdm'],
            likelihood=_ll_w0wacdm,
            n_live=1000,
            filepath=f'chains/nautilus/w0wacdm/{suf}.hdf5',
            pool=pool,
        )
        sampler_w0wacdm.run(verbose=True)
        print(f'\nw0waCDM  log Z = {sampler_w0wacdm.log_z:.3f}')

        # -- Timescape Nautilus Run --------------------------------------------------------
        sampler_ts = Sampler(
            prior=priors['ts'],
            likelihood=_ll_ts,
            n_live=500,
            filepath=f'chains/nautilus/ts/{suf}.hdf5',
            pool=pool,
        )
        sampler_ts.run(verbose=True)
        print(f'\nTimescape  log Z = {sampler_ts.log_z:.3f}')

    samplers = {
        'lcdm':    sampler_lcdm,
        'wcdm':    sampler_wcdm,
        'w0wacdm': sampler_w0wacdm,
        'ts':      sampler_ts,
    }

    return samplers, _mu_at, log_like_bao, log_like_des
