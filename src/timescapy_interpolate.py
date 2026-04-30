import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.integrate import quad
from astropy.constants import c
from astropy import units as u
from joblib import Parallel, delayed
import timescapy as tspy

# speed of light in km/s
_c_kms = c.to(u.km / u.s).value

# ======================================================
# ///                 Timescape                      \\\
# ======================================================


class ts_interpolator:
    """
    Interpolator for Timescape Luminosity distnace.

    """

    def __init__(
        self,
        z_grid=None,
        f_grid=None,
        method="linear",
        n_jobs=-1,  # all cores
    ):
        self.z_grid = np.linspace(0.001, 2.5, 1000) if z_grid is None else z_grid
        self.f_grid = np.linspace(0.001, 0.999, 500) if f_grid is None else f_grid
        self.method = method
        self.n_jobs = n_jobs

        # sample/dummy value of h0 used in calculations.
        # actual h0 fitting in main mcmc code
        self._h0_ref = 70.0

        print("Building table... (TS)")
        self._table = self._build_table()
        self._interp = RegularGridInterpolator(
            (self.z_grid, self.f_grid),
            self._table,
            method=method,
            bounds_error=False,
            fill_value=None,
        )
        print("Done building table!")
        print(f"({len(self.z_grid)} x {len(self.f_grid)}) points")

    # ---------------------------------

    def _g(self, z, fv0):
        """
        Compute a dimensionless version of dL (h0/c * dL) to essentially avoid
        fitting h0 in here, and instead do that in main mcmc as just multiplicative
        factor.

        If there's issues check if this multiplication is okay to do, bc im just thinking
        about that dL \propto c/h0 in lcdm, but this may not be true in ts. See if Wiltshire
        derives it/dA anywhere."""
        # dL = tspy.ts_dL(z, self._h0_ref, fv0)
        cosmo = tspy.timescape(z, self._h0_ref, fv0)
        dL = cosmo.dL()
        dL_scalar = float(np.squeeze(dL))

        return dL_scalar / (_c_kms / self._h0_ref)

    def _make_f_column(self, j, fv0):
        """
        Make a column of z values for each fv0.

        j : parameter for column number.
            e.g, j=0 corresponds to first column/value of fv0"""
        col = np.zeros_like(self.z_grid)
        for i, z in enumerate(self.z_grid):
            # i dont really know if the dL will work for every parameter choice with how complicated
            # the function is, and the root finding, so just going to put nans for when there are errors.
            # will fill later when building table.
            try:
                col[i] = self._g(z, fv0)
            except Exception:
                col[i] = np.nan
        return j, col

    def _build_table(self):
        """
        Loops over fv0 values to make a table of z, fv0.
        Fills in any nan values for when root finder doesn't work."""
        nz = len(self.z_grid)
        nf = len(self.f_grid)
        table = np.zeros((nz, nf))

        results = Parallel(n_jobs=self.n_jobs, backend="loky", verbose=5)(
            delayed(self._make_f_column)(j, fv0) for j, fv0 in enumerate(self.f_grid)
        )

        for j, col in results:
            table[:, j] = col
        for j in range(nf):
            col = table[:, j]
            nans = np.isnan(col)
            if nans.any():
                ok = ~nans
                if ok.any():
                    table[nans, j] = np.interp(
                        self.z_grid[nans], self.z_grid[ok], col[ok]
                    )
        return table

    # ---------------------------------
    def fast_dL(self, z, h0_dressed, fv0):
        # get length of z, whether array or just 1 scalar
        scalar = np.ndim(z) == 0
        # if scalar, change to length 1 array
        z = np.atleast_1d(np.asarray(z, dtype=float))
        query_pts = np.column_stack([z, np.full_like(z, fv0)])
        g = self._interp(query_pts)
        result = (_c_kms / h0_dressed) * g
        return float(result[0]) if scalar else result


# ======================================================
# ///                    LCDM                        \\\
# ======================================================


class lcdm_interpolator:
    """
    Interpolator for LCDM Luminosity distnace.

    """

    def __init__(
        self,
        z_grid=None,
        om_grid=None,
        ol_grid=None,
        method="linear",
        n_jobs=-1,  # all cores
    ):
        self.z_grid = np.linspace(0.001, 2.5, 1000) if z_grid is None else z_grid
        self.om_grid = np.linspace(0.001, 0.999, 200) if om_grid is None else om_grid
        self.ol_grid = np.linspace(0.001, 0.999, 200) if ol_grid is None else ol_grid
        self.method = method
        self.n_jobs = n_jobs

        self._h0_ref = 70.0

        print("Building table... (LCDM)")
        self._table = self._build_table()
        self._interp = RegularGridInterpolator(
            (self.z_grid, self.om_grid, self.ol_grid),
            self._table,
            method=method,
            bounds_error=False,
            fill_value=None,
        )
        print("Done building table!")
        print(
            f"({len(self.z_grid)} x {len(self.om_grid)} x {len(self.ol_grid)}) points"
        )

    # ---------------------------------
    # def _integrand(self, z_prime, om, ol):
    #     oT = om + ol
    #     return 1 / np.sqrt(om * (1 + z_prime) ** 3 + ol + (1 - oT) * (1 + z_prime) ** 2)
    #
    # def _h(self, z, om, ol):
    #     """another dimensionless integral to later turn into Mpc"""
    #     integral, _ = quad(self._integrand, 0, z, args=(om, ol))
    #     return (1 + z) * integral

    # this is an attempt at reintroducing the lcdm code for getting dL estimates.
    # taken from timescapy_oop, and after removing the references to h0

    def _h(self, z, om0, ol0):
        """another dimensionless integral to later turn into Mpc"""
        cosmo = tspy.lcdm(z, self._h0_ref, om0, ol0)
        dL = cosmo.dL()
        dL_scalar = float(np.squeeze(dL))
        return dL_scalar / (_c_kms / self._h0_ref)

    def _make_om_slice(self, j, om):
        nz, nl = len(self.z_grid), len(self.ol_grid)
        slice_ = np.zeros((nz, nl))
        for k, ol in enumerate(self.ol_grid):
            for i, z in enumerate(self.z_grid):
                slice_[i, k] = self._h(z, om, ol)
        return j, slice_

    def _build_table(self):
        nz, nm, nl = len(self.z_grid), len(self.om_grid), len(self.ol_grid)
        table = np.zeros((nz, nm, nl))
        results = Parallel(n_jobs=self.n_jobs, backend="loky", verbose=5)(
            delayed(self._make_om_slice)(j, om) for j, om in enumerate(self.om_grid)
        )
        for j, slice_ in results:
            table[:, j, :] = slice_
        return table

    # ---------------------------------
    def fast_dL(self, z, h0, om0, ol0):
        # get length of z, whether array or just 1 scalar
        scalar = np.ndim(z) == 0
        # if scalar, change to length 1 array
        z = np.atleast_1d(np.asarray(z, dtype=float))

        query_pts = np.column_stack(
            [
                z,
                np.full_like(z, om0),
                np.full_like(z, ol0),
            ]
        )
        h = self._interp(query_pts)
        result = (_c_kms / h0) * h
        return float(result[0]) if scalar else result


# ======================================================
# ///                    wCDM                        \\\
# ======================================================


class wcdm_interpolator:
    """
    Interpolator for wCDM Luminosity distnace.

    """

    def __init__(
        self,
        z_grid=None,
        om_grid=None,
        w_grid=None,
        method="linear",
        n_jobs=-1,  # all cores
    ):
        self.z_grid = np.linspace(0.001, 2.5, 1000) if z_grid is None else z_grid
        self.om_grid = np.linspace(0.001, 0.999, 200) if om_grid is None else om_grid
        self.w_grid = np.linspace(-3.000, -0.34, 200) if w_grid is None else w_grid
        self.method = method
        self.n_jobs = n_jobs

        self._h0_ref = 70.0

        print("Building table... (wCDM)")
        self._table = self._build_table()
        self._interp = RegularGridInterpolator(
            (self.z_grid, self.om_grid, self.w_grid),
            self._table,
            method=method,
            bounds_error=False,
            fill_value=None,
        )
        print("Done building table!")
        print(f"({len(self.z_grid)} x {len(self.om_grid)} x {len(self.w_grid)}) points")

    # ---------------------------------
    # def _integrand(self, z_prime, om, ol):
    #     oT = om + ol
    #     return 1 / np.sqrt(om * (1 + z_prime) ** 3 + ol + (1 - oT) * (1 + z_prime) ** 2)
    #
    # def _h(self, z, om, ol):
    #     """another dimensionless integral to later turn into Mpc"""
    #     integral, _ = quad(self._integrand, 0, z, args=(om, ol))
    #     return (1 + z) * integral

    # this is an attempt at reintroducing the lcdm code for getting dL estimates.
    # taken from timescapy_oop, and after removing the references to h0

    def _h(self, z, om0, w):
        """another dimensionless integral to later turn into Mpc"""
        cosmo = tspy.wcdm(z, self._h0_ref, om0, w)
        dL = cosmo.dL()
        dL_scalar = float(np.squeeze(dL))
        return dL_scalar / (_c_kms / self._h0_ref)

    def _make_om_slice(self, j, om):
        nz, nl = len(self.z_grid), len(self.w_grid)
        slice_ = np.zeros((nz, nl))
        for k, w in enumerate(self.w_grid):
            for i, z in enumerate(self.z_grid):
                slice_[i, k] = self._h(z, om, w)
        return j, slice_

    def _build_table(self):
        nz, nm, nw = len(self.z_grid), len(self.om_grid), len(self.w_grid)
        table = np.zeros((nz, nm, nw))
        results = Parallel(n_jobs=self.n_jobs, backend="loky", verbose=5)(
            delayed(self._make_om_slice)(j, om) for j, om in enumerate(self.om_grid)
        )
        for j, slice_ in results:
            table[:, j, :] = slice_
        return table

    # ---------------------------------
    def fast_dL(self, z, h0, om0, w):
        # get length of z, whether array or just 1 scalar
        scalar = np.ndim(z) == 0
        # if scalar, change to length 1 array
        z = np.atleast_1d(np.asarray(z, dtype=float))

        query_pts = np.column_stack(
            [
                z,
                np.full_like(z, om0),
                np.full_like(z, w),
            ]
        )
        h = self._interp(query_pts)
        result = (_c_kms / h0) * h
        return float(result[0]) if scalar else result


# ======================================================
# ///                   w0waCDM                      \\\
# ======================================================


class w0wacdm_interpolator:
    """
    Interpolator for w0waCDM Luminosity distnace.

    """

    def __init__(
        self,
        z_grid=None,
        om_grid=None,
        w0_grid=None,
        wa_grid=None,
        method="linear",
        n_jobs=-1,  # all cores
    ):
        self.z_grid  = np.linspace(0.001, 2.5,  200) if z_grid  is None else z_grid
        self.om_grid = np.linspace(0.05,  0.60,  50) if om_grid is None else om_grid
        self.w0_grid = np.linspace(-2.5,  0.5,   50) if w0_grid is None else w0_grid
        self.wa_grid = np.linspace(-3.0,  2.0,   50) if wa_grid is None else wa_grid
        self.method = method
        self.n_jobs = n_jobs

        self._h0_ref = 70.0

        print("Building table... (w0waCDM)")
        self._table = self._build_table()
        self._interp = RegularGridInterpolator(
            (self.z_grid, self.om_grid, self.w0_grid, self.wa_grid),
            self._table,
            method=method,
            bounds_error=False,
            fill_value=None,
        )
        print("Done building table!")
        print(
            f"({len(self.z_grid)} x {len(self.om_grid)} x {len(self.w0_grid)} x {len(self.wa_grid)}) points"
        )

    # ---------------------------------
    # def _integrand(self, z_prime, om, ol):
    #     oT = om + ol
    #     return 1 / np.sqrt(om * (1 + z_prime) ** 3 + ol + (1 - oT) * (1 + z_prime) ** 2)
    #
    # def _h(self, z, om, ol):
    #     """another dimensionless integral to later turn into Mpc"""
    #     integral, _ = quad(self._integrand, 0, z, args=(om, ol))
    #     return (1 + z) * integral

    # this is an attempt at reintroducing the lcdm code for getting dL estimates.
    # taken from timescapy_oop, and after removing the references to h0

    def _h(self, z, om0, w0, wa):
        """another dimensionless integral to later turn into Mpc"""
        cosmo = tspy.w0wacdm(z, self._h0_ref, om0, w0, wa)
        dL = cosmo.dL()
        dL_scalar = float(np.squeeze(dL))
        return dL_scalar / (_c_kms / self._h0_ref)

    def _make_om_slice(self, j, om):
        nz, nw0, nwa = len(self.z_grid), len(self.w0_grid), len(self.wa_grid)
        slice_ = np.zeros((nz, nw0, nwa))
        for l, wa in enumerate(self.wa_grid):
            for k, w0 in enumerate(self.w0_grid):
                for i, z in enumerate(self.z_grid):
                    slice_[i, k, l] = self._h(z, om, w0, wa)
        return j, slice_

    def _build_table(self):
        nz, nm, nw0, nwa = (
            len(self.z_grid),
            len(self.om_grid),
            len(self.w0_grid),
            len(self.wa_grid),
        )
        table = np.zeros((nz, nm, nw0, nwa))
        results = Parallel(n_jobs=self.n_jobs, backend="loky", verbose=5)(
            delayed(self._make_om_slice)(j, om) for j, om in enumerate(self.om_grid)
        )
        for j, slice_ in results:
            table[:, j, :, :] = slice_
        return table

    # ---------------------------------
    def fast_dL(self, z, h0, om0, w0, wa):
        # get length of z, whether array or just 1 scalar
        scalar = np.ndim(z) == 0
        # if scalar, change to length 1 array
        z = np.atleast_1d(np.asarray(z, dtype=float))

        query_pts = np.column_stack(
            [
                z,
                np.full_like(z, om0),
                np.full_like(z, w0),
                np.full_like(z, wa),
            ]
        )
        h = self._interp(query_pts)
        result = (_c_kms / h0) * h
        return float(result[0]) if scalar else result


# ======================================================
# ///              save/load results                 \\\
# ======================================================


def save_tables(
    lcdm_interp,
    wcdm_interp,
    w0wacdm_interp,
    ts_interp,
    filepath="ts_lcdm_interp_tables.npz",
):
    np.savez_compressed(
        filepath,
        # lcdm
        lcdm_z=lcdm_interp.z_grid,
        lcdm_om=lcdm_interp.om_grid,
        lcdm_ol=lcdm_interp.ol_grid,
        lcdm_table=lcdm_interp._table,
        # wcdm
        wcdm_z=wcdm_interp.z_grid,
        wcdm_om=wcdm_interp.om_grid,
        wcdm_w=wcdm_interp.w_grid,
        wcdm_table=wcdm_interp._table,
        # w0wacdm
        w0wacdm_z=w0wacdm_interp.z_grid,
        w0wacdm_om=w0wacdm_interp.om_grid,
        w0wacdm_w0=w0wacdm_interp.w0_grid,
        w0wacdm_wa=w0wacdm_interp.wa_grid,
        w0wacdm_table=w0wacdm_interp._table,
        # ts
        ts_z=ts_interp.z_grid,
        ts_f=ts_interp.f_grid,
        ts_table=ts_interp._table,
    )
    print("Table saved at", filepath)


def load_tables(filepath="ts_lcdm_interp_tables.npz", method="linear"):
    data = np.load(filepath)

    # lcdm
    lcdm = lcdm_interpolator.__new__(lcdm_interpolator)
    lcdm.z_grid = data["lcdm_z"]
    lcdm.om_grid = data["lcdm_om"]
    lcdm.ol_grid = data["lcdm_ol"]
    lcdm._table = data["lcdm_table"]
    lcdm.method = method
    lcdm._interp = RegularGridInterpolator(
        (lcdm.z_grid, lcdm.om_grid, lcdm.ol_grid),
        lcdm._table,
        method=method,
        bounds_error=False,
        fill_value=None,
    )
    # wcdm
    wcdm = wcdm_interpolator.__new__(wcdm_interpolator)
    wcdm.z_grid = data["wcdm_z"]
    wcdm.om_grid = data["wcdm_om"]
    wcdm.w_grid = data["wcdm_w"]
    wcdm._table = data["wcdm_table"]
    wcdm.method = method
    wcdm._interp = RegularGridInterpolator(
        (wcdm.z_grid, wcdm.om_grid, wcdm.w_grid),
        wcdm._table,
        method=method,
        bounds_error=False,
        fill_value=None,
    )
    # w0wacdm
    w0wacdm = w0wacdm_interpolator.__new__(w0wacdm_interpolator)
    w0wacdm.z_grid = data["w0wacdm_z"]
    w0wacdm.om_grid = data["w0wacdm_om"]
    w0wacdm.w0_grid = data["w0wacdm_w0"]
    w0wacdm.wa_grid = data["w0wacdm_wa"]
    w0wacdm._table = data["w0wacdm_table"]
    w0wacdm.method = method
    w0wacdm._interp = RegularGridInterpolator(
        (w0wacdm.z_grid, w0wacdm.om_grid, w0wacdm.w0_grid, w0wacdm.wa_grid),
        w0wacdm._table,
        method=method,
        bounds_error=False,
        fill_value=None,
    )
    # ts
    ts = ts_interpolator.__new__(ts_interpolator)
    ts.z_grid = data["ts_z"]
    ts.f_grid = data["ts_f"]
    ts._table = data["ts_table"]
    ts.method = method
    ts._h0_ref = 70.0
    ts._interp = RegularGridInterpolator(
        (ts.z_grid, ts.f_grid),
        ts._table,
        method=method,
        bounds_error=False,
        fill_value=None,
    )

    print(f"Tables loaded from {filepath}")
    return lcdm, wcdm, w0wacdm, ts
