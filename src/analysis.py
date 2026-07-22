import importlib.util
from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import prep_data
# import run_emcee
# import run_nautilus
import timescapy as tspy
import timescapy_interpolate as tsi

def param_names(cfg, tex=True):
    if tex:
        PARAM_NAMES = {
            'lcdm':    [r'$H_0$', r'$\Omega_{m,0}$', r'$\Omega_{\Lambda,0}$'],
            'wcdm':    [r'$H_0$', r'$\Omega_{m,0}$', r'$w$'],
            'w0wacdm': [r'$H_0$', r'$\Omega_{m,0}$', r'$w_0$', r'$w_a$'],
            'ts':      [r'$H_0$', r'$f_{v,0}$'],
        }
        if cfg.get('tsParam') == 'om0':
            PARAM_NAMES['ts'] = [r'$H_0$', r'$\Omega_{m,0}$']
        if cfg.get('fitSoundHor'):
            PARAM_NAMES = {k: v + [r'$r_d$'] for k, v in PARAM_NAMES.items()}
        if cfg.get('fitDeltaM'):
            PARAM_NAMES = {k: v + [r'$\Delta m$'] for k, v in PARAM_NAMES.items()}
    else:
        PARAM_NAMES = {
            'lcdm':    ['h0', 'om0', 'ol0'],
            'wcdm':    ['h0', 'om0', 'w'],
            'w0wacdm': ['h0', 'om0', 'w0', 'wa'],
            'ts':      ['h0', 'fv0'],
        }
        if cfg.get('tsParam') == 'om0':
            PARAM_NAMES['ts'] = ['h0', 'om0']
        if cfg.get('fitSoundHor'):
            PARAM_NAMES = {k: v + ['r_d'] for k, v in PARAM_NAMES.items()}
        if cfg.get('fitDeltaM'):
            PARAM_NAMES = {k: v + ['delta_m'] for k, v in PARAM_NAMES.items()}

    if cfg.get('fixH0') is not None:
        PARAM_NAMES = {k: [n for n in v if n not in (r'$H_0$', 'h0')] for k, v in PARAM_NAMES.items()}
    if cfg.get('fixRd') is not None:
        PARAM_NAMES = {k: [n for n in v if n not in (r'$r_d$', 'r_d')] for k, v in PARAM_NAMES.items()}
    if cfg.get('flatLcdm'):
        PARAM_NAMES['lcdm'] = [n for n in PARAM_NAMES['lcdm']
                               if n not in (r'$\Omega_{\Lambda,0}$', 'ol0')]
    return PARAM_NAMES

def run_suffix(cfg) -> str:
    parts = []

    # datasets
    ds = set(cfg.get('datasets', ('des', 'shoes', 'bao')))
    if ds == {'des', 'shoes', 'bao'}:
        parts.append('all')
    elif ds == {'des', 'shoes'}:
        parts.append('sne')
    elif ds == {'des', 'bao'}:
        parts.append('des')
        parts.append('bao')
    elif ds == {'shoes', 'bao'}:
        parts.append('shoes')
        parts.append('bao')
    elif ds == {'des'}:
        parts.append('desonly')
    elif ds == {'shoes'}:
        parts.append('shoesonly')
    elif ds == {'bao'}:
        parts.append('baoonly')

    # params
    if cfg.get('fitDeltaM'):
        parts.append('dm')
    if cfg.get('fitSoundHor'):
        parts.append('rd')
    if cfg.get('constrainedFv0'):
        parts.append('priorfv0')
    if cfg.get('tsParam') == 'om0':
        parts.append('tsom')
    if cfg.get('constrainedOm0'):
        parts.append('priorom0')
    if cfg.get('excludeDesFromShoes', True):
        parts.append('nooverlap')
    if cfg.get('fixH0') is not None:
        parts.append(f'fixH0_{cfg["fixH0"]:.2f}')
    if cfg.get('fixRd') is not None:
        parts.append(f'fixRd_{cfg["fixRd"]:.2f}')
    if cfg.get('flatLcdm'):
        parts.append('flatlcdm')
    return '_'.join(parts) if parts else 'base'

def emcee_stats(samplers, cfg):
    def chain_stats(sampler, param_names):
        flat = sampler.get_chain(flat=True)
        tau  = sampler.get_autocorr_time(quiet=True)
        af   = sampler.acceptance_fraction
        print(f'  Acceptance: {af.mean():.3f}  (min {af.min():.3f})')
        print(f'  Autocorr:   {dict(zip(param_names, tau.round(1)))}')
        print()
        print(f"  {'Parameter':<14}  {'Median':>10}  {'-1s':>10}  {'+1s':>10}")
        print('  ' + '-'*50)
        medians = {}
        for i, name in enumerate(param_names):
            lo, med, hi = np.percentile(flat[:, i], [16, 50, 84])
            medians[name] = med
            print(f'  {name:<14}  {med:>10.4f}  {lo-med:>10.4f}  {hi-med:>10.4f}')
        print()
        return flat, medians

    _dm_names = ['delta_m'] if cfg.get('fitDeltaM', False) else []
    _rd_names = ['r_d'] if cfg.get('fitSoundHor', False) else []

    names = param_names(cfg, tex=False)

    print('LCDM:')
    flat_lcdm, med_lcdm = chain_stats(samplers['lcdm'], names['lcdm'])
    print('wCDM:')
    flat_wcdm, med_wcdm = chain_stats(samplers['wcdm'], names['wcdm'])
    print('w0waCDM:')
    flat_w0wacdm, med_w0wacdm = chain_stats(samplers['w0wacdm'], names['w0wacdm'])
    print('Timescape:')
    flat_ts, med_ts = chain_stats(samplers['ts'], names['ts'])

    flats = {
        'lcdm':    flat_lcdm,
        'wcdm':    flat_wcdm,
        'w0wacdm': flat_w0wacdm,
        'ts':      flat_ts,
    }

    medians = {
        'lcdm':    med_lcdm,
        'wcdm':    med_wcdm,
        'w0wacdm': med_w0wacdm,
        'ts':      med_ts,
    }

    # print out results and errors to dataframe/csv including 1-sigma errors
    for model, flat in flats.items():
        rows = []
        for i, name in enumerate(medians[model]):
            lo, med, hi = np.percentile(flat[:, i], [16, 50, 84])
            rows.append({'Parameter': name, 'Median': med,
                'minus1s': lo - med, 'plus1s': hi - med})
        df = pd.DataFrame(rows)
        df.to_csv(f'results/params_emcee_{model}_{run_suffix(cfg)}.csv', index=False)

    return flats, medians

def emcee_bic(flats, medians, cfg, _mu_at, log_like_bao, log_like_des):
    # get data
    z_des, dm_des, _, inv_cov_des = prep_data.get_des_data(
        file_path='data/DES/DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie_HD.csv',
        cov_mat_path='data/DES/DES-SN5YR-main/4_DISTANCES_COVMAT/STAT+SYS.npz',
    )
    z_shoes, dm_shoes, _, inv_cov_shoes = prep_data.get_sh0es_data(
        file_path='data/Pantheon+SH0ES/DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat',
        cov_mat_path='data/Pantheon+SH0ES/DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov',
        excludeDesFromShoes=cfg.get('excludeDesFromShoes', True),
    )
    z_bao, _, _ = prep_data.get_bao_data()

    def calc_chi2(data, model_mu, inv_cov):
        d = data - model_mu
        return float(d @ inv_cov @ d)
    
    ds = set(cfg.get('datasets', ('des','shoes','bao')))
    n_data = 0
    if 'des'   in ds: n_data += len(dm_des)
    if 'shoes' in ds: n_data += len(dm_shoes)
    if 'bao'   in ds: n_data += len(z_bao)
    results_chi2 = {}

    names = param_names(cfg, tex=False)
    for name_disp, model_tag in [
        ('LCDM',      'lcdm'),
        ('wCDM',      'wcdm'),
        ('w0waCDM',   'w0wacdm'),
        ('Timescape', 'ts'),
    ]:
        model_names = names[model_tag]
        med = medians[model_tag]
        theta = [med[n] for n in model_names]      
        k = len(model_names)                      

        mu_des = _mu_at(z_des, theta, model_tag)
        mu_shoes = _mu_at(z_shoes, theta, model_tag)

        if 'des' in ds:
            # chi2_des = calc_chi2(dm_des, mu_des, inv_cov_des)
            
            # Use log likelihood for DES to account for covariance matrix
            chi2_des = -2 * log_like_des(theta, model_tag)
        else: 
            chi2_des = 0.0
        if 'shoes' in ds: 
            chi2_shoes = calc_chi2(dm_shoes, mu_shoes, inv_cov_shoes) 
        else:
            chi2_shoes = 0.0
        if 'bao' in ds:
            chi2_bao = -2 * log_like_bao(theta, model_tag) 
        else:
            chi2_bao = 0.0

        chi2_tot = chi2_des + chi2_shoes + chi2_bao

        bic = chi2_tot + k * np.log(n_data)

        results_chi2[name_disp] = dict(chi2_des=chi2_des, chi2_shoes=chi2_shoes,
                                    chi2_bao=chi2_bao, chi2_tot=chi2_tot,
                                    k=k, bic=bic)


    print(f"{'Model':<12} {'k':>3} {'chi2_DES':>10} {'chi2_SH0ES':>10} {'chi2_BAO':>9} {'chi2_tot':>9} {'BIC':>10}")
    print('-' * 67)
    for name, r in results_chi2.items():
        print(f"{name:<12} {r['k']:>3} {r['chi2_des']:>10.1f} {r['chi2_shoes']:>10.1f} "
            f"{r['chi2_bao']:>9.2f} {r['chi2_tot']:>9.1f} {r['bic']:>10.2f}")

    bic_ref = results_chi2['LCDM']['bic']
    print('\nDelta_BIC relative to LCDM:')
    for name, r in results_chi2.items():
        db = r['bic'] - bic_ref
        print(f'  {name:<12}: DELTA_BIC = {db:+.2f}')

    # save to file
    suf = run_suffix(cfg)


    # convert results_chi2 to a list of row dicts and pd.dataframe -> csv
    rows = [{'Model': name, **r} for name, r in results_chi2.items()]
    df = pd.DataFrame(rows)
    df.to_csv(f'results/stats_emcee_{suf}.csv', index=False)

def emcee_corner(flats, cfg):
    CORNER_LABELS = param_names(cfg)
    suf = run_suffix(cfg)

    for title, key in [('LCDM','lcdm'), ('wCDM','wcdm'),
                       ('w0waCDM','w0wacdm'), ('Timescape','ts')]:
        flat = flats[key]
        fname = f'plots/emcee/corner_{key}_emcee_{suf}.png'
        fig = corner.corner(flat, labels=CORNER_LABELS[key],
                            quantiles=[0.16, 0.50, 0.84],
                            show_titles=True, title_fmt='.3f', bins=60, 
                            title_kwargs={'fontsize': 14}, label_kwargs={'fontsize': 18},
                            fill_contours = True, smooth = 1.0, smooth1d = 1.0, plot_datapoints = False,)
        fig.suptitle(f'{title} -- {suf}', y=1.02)
        fig.savefig(fname, dpi=150, bbox_inches='tight')
        plt.show()
        plt.close(fig)
        print(f'Saved: {fname}')

def nautilus_stats(samplers, cfg, _mu_at, log_like_bao, log_like_des):
    import run_nautilus
    run_nautilus._STATE['cfg'] = cfg
    # get data
    z_des, dm_des, _, inv_cov_des = prep_data.get_des_data(
        file_path='data/DES/DES-SN5YR-main/4_DISTANCES_COVMAT/DES-Dovekie_HD.csv',
        cov_mat_path='data/DES/DES-SN5YR-main/4_DISTANCES_COVMAT/STAT+SYS.npz',
    )

    z_shoes, dm_shoes, _, inv_cov_shoes = prep_data.get_sh0es_data(
        file_path='data/Pantheon+SH0ES/DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat',
        cov_mat_path='data/Pantheon+SH0ES/DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov',
        excludeDesFromShoes=cfg.get('excludeDesFromShoes', True),
    )

    z_bao, _, _ = prep_data.get_bao_data()

    def weighted_quantile(values, weights, q):
        """Compute weighted quantile q \u2208 [0,1]."""
        idx = np.argsort(values)
        sv = values[idx]
        sw = weights[idx]
        cw = np.cumsum(sw) / sw.sum()
        return float(np.interp(q, cw, sv))

    PARAM_NAMES = param_names(cfg, tex=False)

    results = {}
    for tag, sampler in samplers.items():
        pts, log_w, log_l = sampler.posterior()
        w   = np.exp(log_w - log_w.max())
        w  /= w.sum()
        names   = PARAM_NAMES[tag]
        medians = {}
        print(f'\n{tag.upper()}  (log Z = {sampler.log_z:.3f})')
        print(f"  {'Parameter':<14}  {'Median':>10}  {'-1σ':>10}  {'+1σ':>10}")
        print('  ' + '-' * 50)
        rows = []
        for i, name in enumerate(names):
            col = pts[:, i]
            lo  = weighted_quantile(col, w, 0.16)
            med = weighted_quantile(col, w, 0.50)
            hi  = weighted_quantile(col, w, 0.84)
            rows.append({'Parameter': name, 'Median': med,
                'minus1s': lo - med, 'plus1s': hi - med})
            medians[name] = med
            print(f'  {name:<14}  {med:>10.4f}  {lo-med:>10.4f}  {hi-med:>10.4f}')
        results[tag] = {
            'pts': pts, 'log_w': log_w, 'log_l': log_l, 'w': w,
            'log_z': sampler.log_z, 'medians': medians,
            'n_params': len(names),
        }
        df = pd.DataFrame(rows)
        df.to_csv(f'results/params_nautilus_{tag}_{run_suffix(cfg)}.csv', index=False)

    log_z_ref = results['lcdm']['log_z']

    def jeffreys(delta_ln_z):
        # From Table 1 of Trotta 2005 https://arxiv.org/abs/0803.4089
        a = abs(delta_ln_z)
        if a < 1.0:   return 'inconclusive'
        if a < 2.5:   return 'moderate'
        if a < 5.0:   return 'strong'
        return 'decisive'

    MODEL_LABELS = {
        'lcdm': 'ΛCDM',
        'wcdm': 'wCDM',
        'w0wacdm': 'w0waCDM',
        'ts': 'Timescape',
    }

    def calc_chi2(data, model_mu, inv_cov):
        d = data - model_mu
        return float(d @ inv_cov @ d)
    
    ds = set(cfg.get('datasets', ('des','shoes','bao')))
    n_data = 0

    if 'des' in ds: 
        n_data += len(dm_des)
    if 'shoes' in ds: 
        n_data += len(dm_shoes)
    if 'bao'in ds: 
        n_data += len(z_bao)

    print(f'N_data = {n_data}')
    print()
    print(f"{'Model':<12} {'k':>3} {'ln_Z':>10} {'Δln_Z':>9} {'Jeffreys':>14} "
        f"{'Direction':>12} {'χ²_DES':>10} {'χ²_SH0ES':>10} {'χ²_BAO':>9} {'χ²_tot':>9}")
    print('-' * 110)

    stats_rows = []
    for tag in ['lcdm', 'wcdm', 'w0wacdm', 'ts']:
        r      = results[tag]
        lz     = r['log_z']
        delta  = lz - log_z_ref
        j      = jeffreys(delta)
        direct = 'favoured' if delta > 0 else 'disfavoured'
        label  = MODEL_LABELS[tag]
        k      = r['n_params']

        params = dict(r['medians'])
        if cfg.get('fixH0') is not None: params['h0']  = cfg['fixH0']
        if cfg.get('fixRd') is not None: params['r_d'] = cfg['fixRd']
        if cfg.get('flatLcdm') and tag == 'lcdm':
            params['ol0'] = 1.0 - params['om0']

        # chi2_des   = calc_chi2(dm_des,   _mu_at(z_des, params, tag),   inv_cov_des)   if 'des'   in ds else 0.0
        chi2_des = -2 * log_like_des(params, tag) if 'des' in ds else 0.0
        chi2_shoes = calc_chi2(dm_shoes, _mu_at(z_shoes, params, tag), inv_cov_shoes) if 'shoes' in ds else 0.0
        chi2_bao   = -2 * log_like_bao(params, tag) if 'bao' in ds else 0.0
        chi2_tot   = chi2_des + chi2_shoes + chi2_bao

        print(f'{label:<12} {k:>3} {lz:>10.3f} {delta:>9.3f} {j:>14} {direct:>12} '
            f'{chi2_des:>10.1f} {chi2_shoes:>10.1f} {chi2_bao:>9.2f} {chi2_tot:>9.1f}')

        stats_rows.append({
            'Model':     label, 'k': k,
            'ln_z':      lz,    'delta_ln_z': delta,
            'jeffreys':  j,     'direction':  direct,
            'chi2_des':  chi2_des, 'chi2_shoes': chi2_shoes,
            'chi2_bao':  chi2_bao, 'chi2_tot':   chi2_tot,
        })

    # add chi2's
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(f'results/stats_nautilus_{run_suffix(cfg)}.csv', index=False)

    return results

def nautilus_corner(results, cfg):

    CORNER_LABELS = param_names(cfg)

    MODEL_LABELS = {
        'lcdm': 'ΛCDM',
        'wcdm': 'wCDM',
        'w0wacdm': 'w0waCDM',
        'ts': 'Timescape',
    }

    suf = run_suffix(cfg)

    for tag in ['lcdm', 'wcdm', 'w0wacdm', 'ts']:
        r      = results[tag]
        pts    = r['pts']
        w      = r['w']
        labels = CORNER_LABELS[tag]
        fig = corner.corner(pts, weights=w, labels=labels, 
                            show_titles=True, title_fmt='.4f', 
                            quantiles=[0.16, 0.5, 0.84], range=[0.998]*pts.shape[1],
                            title_kwargs={'fontsize': 14}, label_kwargs={'fontsize': 18},
                            fill_contours = True, smooth = 1.0, smooth1d = 1.0, plot_datapoints = False,
                            )
        for ax in fig.axes:
            ax.tick_params(which='both', top=True, right=True, labelsize=14)
            ax.grid(alpha=0.3)
        fig.suptitle(f'{MODEL_LABELS[tag]}  (log Z = {r["log_z"]:.2f})', y=1.01)
        fname = f"plots/nautilus/corner_nautilus_{tag}_{suf}.png"
        fig.savefig(fname, bbox_inches='tight', dpi=120)
        plt.show()
        plt.close(fig)
        print(f'Saved {fname}')
