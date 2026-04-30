import astropy as ap
import numpy as np
import scipy.integrate as integrate
import scipy.optimize as optimize
from astropy import units as u
from astropy.constants import c


# ======================================================
# ///                  dL to mu                      \\\
# ======================================================

def dl_to_dm(dL):
    """
    compute μ_model at the observed redshifts.
    Returns an array the same length as z, or NaN if the cosmology is unphysical.
    """
    return 5.0 * np.log10(dL) + 25.0

# ======================================================
# ///                 fv0 <-> om0                    \\\
# ======================================================

def fv0_from_om0(om0):
    """
    compute fv0 from om0.
    Inverts the general timescape relation
    $\Omega_{m,0} = \tfrac{1}{2}(1 - f_{v,0})(2 + f_{v,0})$,
    giving $f_{v,0} = \tfrac{1}{2}(-1 + \sqrt{9 - 8\,\Omega_{m,0}})$.
    """
    num = -1.0 + np.sqrt(9.0 - 8.0 * om0)
    denom = 2.0
    return num / denom

def om0_from_fv0(fv0):
    """
    compute fv0 from om0.
    Inverts the general timescape relation
    $\Omega_{m,0} = \tfrac{1}{2}(1 - f_{v,0})(2 + f_{v,0})$,
    giving $f_{v,0} = \tfrac{1}{2}(-1 + \sqrt{9 - 8\,\Omega_{m,0}})$.
    """
    return 0.5 * (1.0-fv0) * (2.0 + fv0)

# ======================================================
# ///                 Flat LCDM                      \\\
# ======================================================


class lcdm_flat:
    """
    Flat LCDM Simulations
    """

    def __init__(
        self,
        zs,  # array of redshifts
        h0,  # hubble constant
        om0,  # matter density parameter
    ):

        # self.scalar = np.ndim(self.zs) == 0
        # if no parameters passed, make a sample list of redshifts
        # with semi-literature parameter values for func shape testing
        # gotten from the Benchmark Model (Ch 5.5) of Ryden
        self.zs = (
            np.linspace(0, 2.5, 10000)
            if zs is None
            else np.atleast_1d(np.asarray(zs, dtype=float))
        )

        self.h0 = 68 if h0 is None else h0
        self.om0 = 0.39 if om0 is None else om0

        self.ol0 = 1 - self.om0
        self.ot0 = 1
        self.ok0 = 0

        self.c_km_s = c.to(u.km / u.s).value

    def h_z(self):
        """
        Compute H(z) where:
            $H(z) = \frac{\dot a}{a} = H_0 \dot \left[ \frac{\Omega_{m,0}}{a^3} + \frac{1-\Omega_{m,0}-\Omega_{\Lambda,0}}{a^2} + \Omega_{\Lambda,0} \right]^{1/2}$
        from eqn (5.107) of Ryden
        """
        h = np.zeros_like(self.zs)

        for i, z in enumerate(self.zs):
            h[i] = self.h0 * np.sqrt(
                (self.om0) * ((1.0 + z) ** 3.0)
                + (1.0 - self.om0 - self.ol0) * ((1.0 + z) ** 2.0)
                + (self.ol0)
            )

        return h

    def dL(self):
        """
        Compute dL(z) where:
            $dL(z) = S_\kappa(r) \dot (1+z)$
        from eqn (6.28) of Ryden
        """

        def Sk(z):
            """
            Compute S_\kappa(z) where:
                $$S_\kappa(z) = \begin{cases}
                \frac c{H_0} \frac{1}{\sqrt{-\Omega_{\kappa,0}}} \sin\left[H_0 \sqrt{-\Omega_{\kappa,0}} \int_0^{z_g} \frac{dz}{H(z)} \right]    & \text{if } \kappa = +1 \\
                c \int_0^{z_g} \frac{dz}{H(z)}    & \text{if } \kappa = 0 \\
                \frac c{H_0} \frac{1}{\sqrt{\Omega_{\kappa,0}}} \sinh\left[H_0 \sqrt{\Omega_{\kappa,0}} \int_0^{z_g} \frac{dz}{H(z)} \right]     & \text{if } \kappa = -1
                \end{cases}$$
            from own work (see notebook)
            """

            def _integrand(z_prime):
                """
                Integrand = 1/H(z) where H(z) is computed independently of the above
                function h_z(z) for safety, and since this takes one value at a time
                rather than h_z(z) which works with arrays of redshifts
                """
                return 1.0 / (
                    self.h0
                    * np.sqrt(
                        (self.om0) * ((1.0 + z_prime) ** 3.0)
                        + (1.0 - self.om0 - self.ol0) * ((1.0 + z_prime) ** 2.0)
                        + (self.ol0)
                    )
                )


            Sk = self.c_km_s * integrate.quad(_integrand, 0, z)[0]
            return Sk

        dL = np.zeros_like(self.zs)

        for i, z in enumerate(self.zs):
            dL[i] = Sk(z) * (1.0 + z)

        # return float(dL[0]) if self.scalar else dL
        return dL

    def dA(self):
        """
        Compute dA where:
            $dA = \frac{dL}{(1+z)^2}$
        from eqn (6.36) of Ryden
        """
        dA = np.zeros_like(self.zs)
        dL = self.dL()

        for i, z in enumerate(self.zs):
            dA[i] = dL[i] / ((1 + z) ** 2)

        return dA

    def DM(self):
        """
        Compute DV where:
            $DM = d_A (1+z)$
        from eqn (18) of Hogg, 200 (in zotero, also @ https://lweb.cfa.harvard.edu/~dfabricant/huchra/ay145/distanceMeasuresInCosmology.pdf )"""

        DM = np.zeros_like(self.zs)
        dA = self.dA()

        for i, z in enumerate(self.zs):
            DM[i] = dA[i] * (1 + z)

        return DM


# ======================================================
# ///                    LCDM                        \\\
# ======================================================


class lcdm:
    """
    Curvature-allowed LCDM Simulations
    """

    def __init__(
        self,
        zs,  # array of redshifts
        h0,  # hubble constant
        om0,  # matter density parameter
        ol0,  # lambda density parameter
    ):
        # self.scalar = np.ndim(self.zs) == 0
        # if no parameters passed, make a sample list of redshifts
        # with semi-literature parameter values for func shape testing
        # gotten from the Benchmark Model (Ch 5.5) of Ryden
        self.zs = (
            np.linspace(0, 2.5, 10000)
            if zs is None
            else np.atleast_1d(np.asarray(zs, dtype=float))
        )
        self.h0 = 68 if h0 is None else h0
        self.om0 = 0.39 if om0 is None else om0
        self.ol0 = 0.61 if ol0 is None else ol0

        self.ot0 = self.om0 + self.ol0
        self.ok0 = 1 - self.ot0

        self.c_km_s = c.to(u.km / u.s).value

    def h_z(self):
        """
        Compute H(z) where:
            $H(z) = \frac{\dot a}{a} = H_0 \dot \left[ \frac{\Omega_{m,0}}{a^3} + \frac{1-\Omega_{m,0}-\Omega_{\Lambda,0}}{a^2} + \Omega_{\Lambda,0} \right]^{1/2}$
        from eqn (5.107) of Ryden
        """
        h = np.zeros_like(self.zs)

        for i, z in enumerate(self.zs):
            h[i] = self.h0 * np.sqrt(
                (self.om0) * ((1.0 + z) ** 3.0)
                + (1.0 - self.om0 - self.ol0) * ((1.0 + z) ** 2.0)
                + (self.ol0)
            )

        return h

    def dL(self):
        """
        Compute dL(z) where:
            $dL(z) = S_\kappa(r) \dot (1+z)$
        from eqn (6.28) of Ryden
        """

        def Sk(z):
            """
            Compute S_\kappa(z) where:
                $$S_\kappa(z) = \begin{cases}
                \frac c{H_0} \frac{1}{\sqrt{-\Omega_{\kappa,0}}} \sin\left[H_0 \sqrt{-\Omega_{\kappa,0}} \int_0^{z_g} \frac{dz}{H(z)} \right]    & \text{if } \kappa = +1 \\
                c \int_0^{z_g} \frac{dz}{H(z)}    & \text{if } \kappa = 0 \\
                \frac c{H_0} \frac{1}{\sqrt{\Omega_{\kappa,0}}} \sinh\left[H_0 \sqrt{\Omega_{\kappa,0}} \int_0^{z_g} \frac{dz}{H(z)} \right]     & \text{if } \kappa = -1
                \end{cases}$$
            from own work (see notebook)
            """

            def _integrand(z_prime):
                """
                Integrand = 1/H(z) where H(z) is computed independently of the above
                function h_z(z) for safety, and since this takes one value at a time
                rather than h_z(z) which works with arrays of redshifts
                """
                return 1.0 / (
                    self.h0
                    * np.sqrt(
                        (self.om0) * ((1.0 + z_prime) ** 3.0)
                        + (1.0 - self.om0 - self.ol0) * ((1.0 + z_prime) ** 2.0)
                        + (self.ol0)
                    )
                )

            if abs(self.ot0 - 1.0) < 1e-9:  # flat
                Sk = self.c_km_s * integrate.quad(_integrand, 0, z)[0]
            elif self.ot0 < 1:  # open
                Sk = (
                    (self.c_km_s / self.h0)
                    * (1.0 / np.sqrt(self.ok0))
                    * np.sinh(
                        self.h0
                        * np.sqrt(self.ok0)
                        * integrate.quad(_integrand, 0, z)[0]
                    )
                )
            elif self.ot0 > 1:  # closed
                Sk = (
                    (self.c_km_s / self.h0)
                    * (1.0 / np.sqrt(-1.0 * self.ok0))
                    * np.sin(
                        self.h0
                        * np.sqrt(-1.0 * self.ok0)
                        * integrate.quad(_integrand, 0, z)[0]
                    )
                )
            else:
                Sk = np.nan
                print("Error: Unworkable value of ok0 =", str(self.ok0))
                quit()
            return Sk

        dL = np.zeros_like(self.zs)

        for i, z in enumerate(self.zs):
            dL[i] = Sk(z) * (1.0 + z)

        # return float(dL[0]) if self.scalar else dL
        return dL

    def dA(self):
        """
        Compute dA where:
            $dA = \frac{dL}{(1+z)^2}$
        from eqn (6.36) of Ryden
        """
        dA = np.zeros_like(self.zs)
        dL = self.dL()

        for i, z in enumerate(self.zs):
            dA[i] = dL[i] / ((1 + z) ** 2)

        return dA

    def DM(self):
        """
        Compute DV where:
            $DM = d_A (1+z)$
        from eqn (18) of Hogg, 200 (in zotero, also @ https://lweb.cfa.harvard.edu/~dfabricant/huchra/ay145/distanceMeasuresInCosmology.pdf )"""

        DM = np.zeros_like(self.zs)
        dA = self.dA()

        for i, z in enumerate(self.zs):
            DM[i] = dA[i] * (1 + z)

        return DM


# ======================================================
# ///                     wCDM                       \\\
# ======================================================


class wcdm:
    """
    wCDM Simulations
    """

    def __init__(
        self,
        zs,  # array of redshifts
        h0,  # hubble constant
        om0,  # matter density parameter
        w,  # w-parameter of dark energy
    ):
        # self.scalar = np.ndim(self.zs) == 0
        # if no parameters passed, make a sample list of redshifts
        # with semi-literature parameter values for func shape testing
        # gotten from the Benchmark Model (Ch 5.5) of Ryden
        self.zs = (
            np.linspace(0, 2.5, 10000)
            if zs is None
            else np.atleast_1d(np.asarray(zs, dtype=float))
        )
        self.h0 = 68 if h0 is None else h0
        self.om0 = 0.39 if om0 is None else om0
        self.w = -0.98 if w is None else w

        # ordinary lambda density parameter
        self.ode0 = 1.0 - self.om0

        # self.ot0 = self.om0 + self.ode0
        # self.ok0 = 1 - self.ot0

        self.c_km_s = c.to(u.km / u.s).value

    def h_z(self):
        """
        Compute H(z) where:
            $H(z) = \frac{\dot a}{a} = H_0 \dot \left[ \frac{\Omega_{m,0}}{a^3} + \frac{1-\Omega_{m,0}-\Omega_{\Lambda,0}}{a^2} + \Omega_{\Lambda,0} \right]^{1/2}$
        from eqn (5.107) of Ryden
        """
        h = np.zeros_like(self.zs)

        for i, z in enumerate(self.zs):
            ode = self.ode0 * (1.0 + z) ** (3.0 * (1 + self.w))
            ot = 1.0

            h[i] = self.h0 * np.sqrt(
                (self.om0) * ((1.0 + z) ** 3.0)
                + (1.0 - ot) * ((1.0 + z) ** 2.0)
                + (ode)
            )

        return h

    def dL(self):
        """
        Compute dL(z) where:
            $dL(z) = S_\kappa(r) \dot (1+z)$
        from eqn (6.28) of Ryden
        """

        def Sk(z):
            """
            Compute S_\kappa(z) where:
                $$S_\kappa(z) = \begin{cases}
                \frac c{H_0} \frac{1}{\sqrt{-\Omega_{\kappa,0}}} \sin\left[H_0 \sqrt{-\Omega_{\kappa,0}} \int_0^{z_g} \frac{dz}{H(z)} \right]    & \text{if } \kappa = +1 \\
                c \int_0^{z_g} \frac{dz}{H(z)}    & \text{if } \kappa = 0 \\
                \frac c{H_0} \frac{1}{\sqrt{\Omega_{\kappa,0}}} \sinh\left[H_0 \sqrt{\Omega_{\kappa,0}} \int_0^{z_g} \frac{dz}{H(z)} \right]     & \text{if } \kappa = -1
                \end{cases}$$
            from own work (see notebook)
            """

            # from Zhang et al., 2026, https://iopscience.iop.org/article/10.3847/1538-4357/ae4738/pdf
            ode = self.ode0 * (1.0 + z) ** (3.0 * (1 + self.w))
            # assuming flat as per DESI https://journals.aps.org/prd/pdf/10.1103/tr6y-kpc6
            ot = 1.0
            ok = 0.0

            def _integrand(z_prime):
                """
                Integrand = 1/H(z) where H(z) is computed independently of the above
                function h_z(z) for safety, and since this takes one value at a time
                rather than h_z(z) which works with arrays of redshifts
                """
                # ode prime for specific z prime we're at
                ode_prime = self.ode0 * (1.0 + z_prime) ** (3.0 * (1.0 + self.w))
                denom = (self.om0) * ((1.0 + z_prime) ** 3.0) + (ode_prime)

                # make sure denom is physical/won't break
                if denom <= 0.0:
                    return np.inf

                return 1.0 / (self.h0 * np.sqrt(denom))

            try:
                Sk = self.c_km_s * integrate.quad(_integrand, 0, z)[0]
            except Exception:
                return np.nan

            return Sk

        dL = np.zeros_like(self.zs)

        for i, z in enumerate(self.zs):
            dL[i] = Sk(z) * (1.0 + z)

        # return float(dL[0]) if self.scalar else dL
        return dL

    def dA(self):
        """
        Compute dA where:
            $dA = \frac{dL}{(1+z)^2}$
        from eqn (6.36) of Ryden
        """
        dA = np.zeros_like(self.zs)
        dL = self.dL()

        for i, z in enumerate(self.zs):
            dA[i] = dL[i] / ((1 + z) ** 2)

        return dA

    def DM(self):
        """
        Compute DV where:
            $DM = d_A (1+z)$
        from eqn (18) of Hogg, 200 (in zotero, also @ https://lweb.cfa.harvard.edu/~dfabricant/huchra/ay145/distanceMeasuresInCosmology.pdf )"""

        DM = np.zeros_like(self.zs)
        dA = self.dA()

        for i, z in enumerate(self.zs):
            DM[i] = dA[i] * (1 + z)

        return DM


# ======================================================
# ///                    w0waCDM                     \\\
# ======================================================


class w0wacdm:
    """
    w0waCDM Simulations
    """

    def __init__(
        self,
        zs,  # array of redshifts
        h0,  # hubble constant
        om0,  # matter density parameter
        w0,  # w_0-parameter of dark energy
        wa,  # w_a-parameter of dark energy
    ):
        # self.scalar = np.ndim(self.zs) == 0
        # if no parameters passed, make a sample list of redshifts
        # with semi-literature parameter values for func shape testing
        # gotten from the Benchmark Model (Ch 5.5) of Ryden
        self.zs = (
            np.linspace(0, 2.5, 10000)
            if zs is None
            else np.atleast_1d(np.asarray(zs, dtype=float))
        )
        self.h0 = 68 if h0 is None else h0
        self.om0 = 0.39 if om0 is None else om0
        # from Capozziello et al., 2025 for DES 5-yr.
        # top of page 5
        self.w0 = -0.803 if w0 is None else w0
        self.wa = -0.72 if wa is None else wa

        self.ode0 = 1.0 - self.om0
        # self.ot0 = self.om0 + self.ode0
        # self.ok0 = 1 - self.ot0

        self.c_km_s = c.to(u.km / u.s).value

    def h_z(self):
        """
        Compute H(z) where:
            $H(z) = \frac{\dot a}{a} = H_0 \dot \left[ \frac{\Omega_{m,0}}{a^3} + \frac{1-\Omega_{m,0}-\Omega_{\Lambda,0}}{a^2} + \Omega_{\Lambda,0} \right]^{1/2}$
        from eqn (5.107) of Ryden
        """
        h = np.zeros_like(self.zs)

        for i, z in enumerate(self.zs):
            ode = (
                self.ode0
                * ((1.0 + z) ** (3.0 * (1 + self.w0 + self.wa)))
                * np.exp(-3.0 * self.wa * (z / (1.0 + z)))
            )
            ot = 1.0

            h[i] = self.h0 * np.sqrt(
                (self.om0) * ((1.0 + z) ** 3.0)
                + (1.0 - ot) * ((1.0 + z) ** 2.0)
                + (ode)
            )

        return h

    def dL(self):
        """
        Compute dL(z) where:
            $dL(z) = S_\kappa(r) \dot (1+z)$
        from eqn (6.28) of Ryden
        """

        def Sk(z):
            """
            Compute S_\kappa(z) where:
                $$S_\kappa(z) = \begin{cases}
                \frac c{H_0} \frac{1}{\sqrt{-\Omega_{\kappa,0}}} \sin\left[H_0 \sqrt{-\Omega_{\kappa,0}} \int_0^{z_g} \frac{dz}{H(z)} \right]    & \text{if } \kappa = +1 \\
                c \int_0^{z_g} \frac{dz}{H(z)}    & \text{if } \kappa = 0 \\
                \frac c{H_0} \frac{1}{\sqrt{\Omega_{\kappa,0}}} \sinh\left[H_0 \sqrt{\Omega_{\kappa,0}} \int_0^{z_g} \frac{dz}{H(z)} \right]     & \text{if } \kappa = -1
                \end{cases}$$
            from own work (see notebook)
            """

            # from Zhang et al., 2026, https://iopscience.iop.org/article/10.3847/1538-4357/ae4738/pdf
            ode = (
                self.ode0
                * ((1.0 + z) ** (3.0 * (1 + self.w0 + self.wa)))
                * np.exp(-3.0 * self.wa * (z / (1.0 + z)))
            )
            ot = 1.0
            ok = 0.0

            def _integrand(z_prime):
                """
                Integrand = 1/H(z) where H(z) is computed independently of the above
                function h_z(z) for safety, and since this takes one value at a time
                rather than h_z(z) which works with arrays of redshifts
                """
                ode_prime = (
                    self.ode0
                    * ((1.0 + z_prime) ** (3.0 * (1 + self.w0 + self.wa)))
                    * np.exp(-3.0 * self.wa * (z_prime / (1.0 + z_prime)))
                )
                denom = (self.om0) * ((1.0 + z_prime) ** 3.0) + (ode_prime)

                return 1.0 / (self.h0 * np.sqrt(denom))

            try:
                Sk = self.c_km_s * integrate.quad(_integrand, 0, z)[0]
            except Exception:
                return np.nan

            return Sk

        dL = np.zeros_like(self.zs)

        for i, z in enumerate(self.zs):
            dL[i] = Sk(z) * (1.0 + z)

        # return float(dL[0]) if self.scalar else dL
        return dL

    def dA(self):
        """
        Compute dA where:
            $dA = \frac{dL}{(1+z)^2}$
        from eqn (6.36) of Ryden
        """
        dA = np.zeros_like(self.zs)
        dL = self.dL()

        for i, z in enumerate(self.zs):
            dA[i] = dL[i] / ((1 + z) ** 2)

        return dA

    def DM(self):
        """
        Compute DV where:
            $DM = d_A (1+z)$
        from eqn (18) of Hogg, 200 (in zotero, also @ https://lweb.cfa.harvard.edu/~dfabricant/huchra/ay145/distanceMeasuresInCosmology.pdf )"""

        DM = np.zeros_like(self.zs)
        dA = self.dA()

        for i, z in enumerate(self.zs):
            DM[i] = dA[i] * (1 + z)

        return DM


# # ======================================================
# # ///                 Timescape                      \\\
# # ======================================================


class timescape:
    """
    Timescape Simulations
    """

    def __init__(
        self,
        zs,  # array of redshifts
        d_h0,  # dressed h0, seen by wall observers
        fv0=None,  # present day void fraction
        om0=None,
    ):
        if (fv0 is None) == (om0 is None):
            raise ValueError("Pass exactly one of fv0 or om0")
        if om0 is not None:
            fv0 = fv0_from_om0(om0)

        # if no parameters passed, make a sample list of redshifts
        # with semi-literature parameter values for func shape testing

        self.zs = (
            np.linspace(0, 2.5, 10000)
            if zs is None
            else np.atleast_1d(np.asarray(zs, dtype=float))
        )
        self.d_h0 = 61.7 if d_h0 is None else d_h0
        self.fv0 = 0.762 if fv0 is None else fv0

        # convert dressed and bare h0 to units of 1/s for simplicity
        self.d_h0 = (self.d_h0 * u.km / u.s / u.Mpc).to(1 / u.s).value
        # bare h0 also in 1/s
        self.b_h0 = (self.d_h0 * 2.0 * (2.0 + self.fv0)) / (
            4.0 * self.fv0**2 + self.fv0 + 4.0
        )  # rearranged eqn 25 from Wiltshire 2007 "Exact Solution..."
        self.t0 = (
            (2.0 + self.fv0) / (3.0 * self.b_h0)
        )  # age of universe from just before eqn (24) of Wiltshire 2007 "Exact Solution...", in units of seconds
        self.b = (2.0 * (1 - self.fv0) * (2.0 + self.fv0)) / (
            9.0 * self.fv0 * self.b_h0
        )

        self.c_km_s = c.to(u.km / u.s).value

    def fv(self, t):
        """
        Return void fraction as a function of time, where:
            $f_\text{v}(t) = \frac{3f_\text{v0}\overline H_0t}{3f_\text{v0}\overline H_0t+(1-f_\text{v0})(2+f_\text{v0})}$
        from eqn (A7 / 38) of Lane et al., 2024
        """
        return (3.0 * self.fv0 * self.b_h0 * t) / (
            3.0 * self.fv0 * self.b_h0 * t + (1.0 - self.fv0) * (2.0 + self.fv0)
        )

    def _t_to_z(self, t):
        """
        Convert given times to redshifts $z$ using:
            $z = -1 + \frac{2^{4/3}t^{1/3}(t+b)}{f_\text{v0}^{1/3}\overline H_0 t(2t+3b)^{4/3}}$
        from eqn (38) of Wiltshire, 2009, "Average Observational Quantities..."
        """
        return -1.0 + (2.0 ** (4.0 / 3.0) * t ** (1.0 / 3.0) * (t + self.b)) / (
            self.fv0 ** (1.0 / 3.0)
            * self.b_h0
            * t
            * (2.0 * t + 3.0 * self.b) ** (4.0 / 3.0)
        )

    def dA(self):
        """
        Compute dA(t) where:
            $d_A = c t^{2/3} (\mathcal{F}(t_0) - \mathcal{F}(t))$
        from eqn (A5) of Lane et al., 2024
        """

        def _t(z):
            """
            Solve an intermediate function, g(t), which is essentially:
            $$\text{Using } (1+z) = \frac{(2+f_\text{v})f_\text{v}^{1/3}}{3f_\text{v0}^{1/3}\overline H t} \\
            (1+z) - (1+z) = 0 \text{ so swap one for reformulation in terms of time:} \\
                \frac{(2+f_\text{v})f_\text{v}^{1/3}}{3f_\text{v0}^{1/3}\overline H t} - (1+z) = 0 $$
            Then by finding root of g(t) = 0 or g(z) = 0, can get to z or t.
            """

            def _g(t, z):
                fv_val = self.fv(t)
                return (
                    ((2.0 + fv_val) * fv_val ** (1.0 / 3.0))
                    / (3.0 * self.fv0 ** (1.0 / 3.0) * self.b_h0 * t)
                ) - (1 + z)

            lower_limit = 1.0e-8 / self.b_h0
            upper_limit = 1.1 / self.b_h0

            time_root = optimize.brentq(
                _g, lower_limit, upper_limit, args=(z), maxiter=400
            )
            return time_root

        def _bigf(t):
            """
            Return \mathcal{F} as a function of Time where:
            $\mathcal{F} = 2t^{1/3} + \frac{b^{1/3}}{6} \ln{ \frac{(t^{1/3} + b^{1/3})^2}{t^{2/3} - b^{1/3}t^{1/3} + b^{2/3}}} + \frac{b^{1/3}}{\sqrt{3}} \arctan{\frac{2t^{1/3}-b^{1/3}}{\sqrt{3} b^{1/3}}}$
            to evaluate dA. From eqn (A5) of Lane et al., 2024
            """
            return (
                2.0 * t ** (1.0 / 3.0)
                + self.b ** (1.0 / 3.0)
                / 6.0
                * np.log(
                    ((t ** (1.0 / 3.0) + self.b ** (1.0 / 3.0)) ** (2.0))
                    / (
                        t ** (2.0 / 3.0)
                        - self.b ** (1.0 / 3.0) * t ** (1.0 / 3.0)
                        + self.b ** (2.0 / 3.0)
                    )
                )
                + (self.b ** (1.0 / 3.0) / np.sqrt(3.0))
                * np.arctan(
                    (2.0 * t ** (1.0 / 3.0) - self.b ** (1.0 / 3.0))
                    / (np.sqrt(3.0) * self.b ** (1.0 / 3.0))
                )
            )

        dH_mpc = (c / (self.b_h0 / u.s)).to(u.Mpc).value

        dA = np.zeros_like(self.zs)

        for i, z in enumerate(self.zs):
            if z == 0:
                dA[i] = 0.0
            else:
                t = _t(z)  # in seconds
                dA[i] = (
                    self.b_h0
                    * dH_mpc
                    * (t ** (2.0 / 3.0) * (_bigf(self.t0) - _bigf(t)))
                )

        return dA

    def dL(self):
        """
        Compute dL(z) where:
            $d_L = (1+z)^2 d_A$
        """

        dL = (1 + self.zs) ** (2.0) * self.dA()

        return dL
