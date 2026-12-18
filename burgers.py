"""
===========================================
Class for solving the 1D Burgers' equation
===========================================
"""

from collections import OrderedDict
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
from scipy.special import factorial, erf, erfc
from math import comb
from tqdm import tqdm
import warnings

class Burgers:
    """
    ===========================================
    Class for solving the 1D Burgers' equation:

        u_t + uu_x = 1/Re u_xx + f
        x in [0, 1]
        f = 1
        u(0) = u(1) = 0

    Method: finite element with linear basis
    functions
    ===========================================
    """

    def __init__(self, nel, Re, a, dt, ubarn, p=200, sgs='tau',
                 int_factor_rule = 'trapz', Q = 2, Q_sgs = 3):
        """
        Initialize object

        Parameters
        ----------
        nel : int
            Number of elements.
        Re : float
            Reynolds number.
        a : array
            Advection velocity around which solution is linearized
        dt : float
            Time step size.
        p : int
            Number of fine-scale points inside large-scale element. Default 
            is 200.
        sgs : string
            Name of the (tau) sgs model. Default is 'tau'. Other options
            include 'none', 'shakib' and 'uprime'.
        int_factor_rule : string
            How to compute the integrating factor. Either via quadrature (trapz)
            or using the analytic expression ('lin'). The latter is only valid
            when the velocity is elementwise linear.
        Q : integer
            The number of quadrature points to use.
        Q_sgs : integer
            The number of quadrature points to use for the SGS term. Only relevant
            for the full u' model.

        Returns
        -------
        None.

        """

        # number of elements
        self.nel = nel
        # mesh size
        self.h = 1 / nel
        # reynolds number
        self.Re = Re
        # number of fine-scale points inside large-scale element
        self.p = p
        # advection velocity
        self.a_e = {} # p-point advection velocity inside each element
        self.set_a(a)
        # fine-scale mesh size
        self.hf = self.h / (self.p - 1)
        # large-scale mesh
        self.X = np.linspace(0, 1, nel + 1)
        # fine-scale element mesh
        self.xx = np.linspace(0, self.h, self.p)
        xx1, xx2 = np.meshgrid(self.xx, self.xx)
        xx1 = xx1.T
        xx2 = xx2.T
        # indices x <= y
        self.idx_x_lt_y = np.where(xx1.T <= xx2.T)
        # indices x > y
        self.idx_x_gt_y = np.where(xx1.T > xx2.T)

        # how to compute the integrating factor mu
        self.int_factor_rule = int_factor_rule
        if int_factor_rule == 'trapz' and sgs != 'none':
            print('Using the trapezoidal rule for computing the integrating factor.')
            self.int_factor = self.int_factor_trapezoid
        elif int_factor_rule == 'lin' and sgs != 'none':
            print('Using the analytic expression for computing the integrating factor.')
            self.int_factor = self.int_factor_lin

        # init large, small velocity and tau
        self.ubar = a
        self.ubarn = ubarn
        self.uprime = {}
        for e in range(self.nel):
            self.uprime[e] = np.zeros([self.p])
        self.tau = np.zeros([self.nel])

        self.dt = dt

        # specify the SGS per element
        if type(sgs) == str:
            # same model for all elements
            self.sgs = [sgs for e in range(nel)]
        elif type(sgs) == list:
            # user specified list
            assert len(sgs) == self.nel, f"User-specified sgs list must contain nel={nel} entries"
            self.sgs = sgs
        
        # GQ points and weights
        self.Q = Q
        self.epsi, wi = np.polynomial.legendre.leggauss(self.Q)
        # the constant (b-a)/2 (see definition GQ)
        self.wi = wi * self.h / 2

        # GQ points for use on the SGS term
        self.Q_sgs = Q_sgs
        self.epsi_sgs, wi_sgs = np.polynomial.legendre.leggauss(self.Q_sgs)
        self.wi_sgs = wi_sgs * self.h / 2

    def set_a(self, a):
        """
        Set the advection velocity a

        Parameters
        ----------
        a : array, shape (nel+1,)
            The advection velocity.

        Returns
        -------
        None.

        """

        assert a.size == self.nel + 1, r"a is not of size %d" % (self.nel + 1,)

        if a.ndim == 2:
            a = a.flatten()

        self.a = a

        for e in range(self.nel):
            self.a_e[e] = np.linspace(a[e], a[e + 1], self.p)

    def get_u(self):
        """
        Return ubar + u' over the whole domain.

        Returns
        -------
        u : array, shape ((p - 1) * nel + 1, 1)
            u = ubar + u'.

        """

        p = self.p
        u = np.zeros([(p - 1) * self.nel + 1])

        for e in range(self.nel):
            u_e = self.ubar[e]
            u_ep1 = self.ubar[e + 1]
            uprime = self.uprime[e]#.reshape([p, 1])
            u[e * (p - 1) : (e + 1) * (p - 1) + 1] = np.linspace(u_e, u_ep1, p) + uprime

        return u

    def sse_solve(self):
        """
        Compute the SSE solution, either the tau values of full uprime
        profiles.

        Returns
        -------
        None.

        """

        for e in range(self.nel):

            if self.sgs[e] == 'shakib':
                self.tau[e] = self.get_tau_shakib(self.a_e[e])
            elif self.sgs[e] == 'tau':
                self.tau[e] = self.get_tau(self.a_e[e], e=e)
            elif self.sgs[e] == 'tau_supg':
                self.tau[e] = self.get_tau_supg(self.a_e[e])
            elif self.sgs[e] == 'tau_inf':
                self.tau[e] = self.get_tau_inf(self.a_e[e])     
            elif self.sgs[e] == 'tau_local':
                self.tau[e] = self.get_tau_local(e)     
            elif self.sgs[e] == 'tau_constant_a':
                self.tau[e] = self.get_tau_constant_a(self.a_e[e])
            elif self.sgs[e] == 'uprime':
                ubare = (self.ubar[e+1] - self.ubar[e]) / self.h * self.xx + self.ubar[e]
                ubare_n = (self.ubarn[e+1] - self.ubarn[e]) / self.h * self.xx + self.ubarn[e]
                dudt_e = (ubare - ubare_n) / self.dt
                uprime = self.get_uprime(self.a_e[e], dudt = dudt_e)
                self.uprime[e] = uprime
            elif self.sgs[e] == 'utilde_prime':
                ubare = (self.ubar[e+1] - self.ubar[e]) / self.h * self.xx + self.ubar[e]
                ubare_n = (self.ubarn[e+1] - self.ubarn[e]) / self.h * self.xx + self.ubarn[e]
                dudt_e = (ubare - ubare_n) / self.dt
                utilde_prime = self.get_utilde_prime(self.a_e[e], dudt=dudt_e)
                self.uprime[e] = utilde_prime

    def lse_assembly(self, ubarn):
        """
        Assemble the matrices the steady-state Burgers' equation.

        K ubar = F

        Parameters
        ----------
        ubarn : array, shape (n_el + 1)
            LSE solution of previous time step

        Returns
        -------
        K : array, size (nel + 1, nel + 1)
            The LHS matrix
        F : array, size (nel + 1, 1)
            The RHS vector

        """

        # allocate memory
        K = np.zeros([self.nel + 1, self.nel + 1])
        F = np.zeros([self.nel + 1 , 1])

        # forcing term
        f = np.ones([self.nel + 1, 1])

        for e in range(self.nel):

            # CALCULATE VALUES SHAPE FUNCTIONS
            XA1 = e * self.h
            XA2 = (e + 1) * self.h

            # global position Gauss. Quad. Eval. points
            x = (self.h * self.epsi + XA1 + XA2) / 2

            # value of shape functions at those points
            N1, N2 = shape(x, XA1, XA2)
            # N1 = 0.5 * (1 - self.epsi)
            # N2 = 0.5 * (1 + self.epsi)

            # value of derivatives of shape func. (are const) at those points
            N1x, N2x = der_shape(self.h, self.Q)

            # find the index of the small-scale elements corresponding to
            # the GQ points
            idx = np.floor((x - XA1) / self.hf).astype('int')

            # grid points of the fine-scale elements
            XA1f = XA1 + self.xx[idx]
            XA2f = XA1 + self.xx[idx + 1]

            # compute small-scale shape functions over the (different)
            # small-scale elements
            N1f, N2f = shape(x, XA1f, XA2f)
            N1xf, N2xf = der_shape(self.hf, self.Q)

            # Here a_e is the (possibly) enriched advection velocity.
            ai = N1f * self.a_e[e][idx] + N2f * self.a_e[e][idx + 1]

            # advection velocity derivative at GQ points
            # ai_x = N1x * self.a[e] + N2x * self.a[e + 1]
            ai_x = N1xf * self.a_e[e][idx] + N2xf * self.a_e[e][idx + 1]

            # ubar at time n at GQ points
            ubarni = N1 * ubarn[e] + N2 * ubarn[e + 1]

            # forcing term at GQ points
            fi = N1 * f[e] + N2 * f[e + 1]

            tau_e = self.tau[e]

            # ASSEMBLY LOCAL ELEMENT MATRICES

            k11 = np.sum(N1 * N1 * self.wi)
            k12 = np.sum(N1 * N2 * self.wi)
            k21 = np.sum(N2 * N1 * self.wi)
            k22 = np.sum(N2 * N2 * self.wi)

            K_dt = 1 / self.dt * np.array([[k11, k12], [k21, k22]])

            K_e = K_dt

            k11 = np.sum(N1 * ai * N1x * self.wi)
            k12 = np.sum(N1 * ai * N2x * self.wi)
            k21 = np.sum(N2 * ai * N1x * self.wi)
            k22 = np.sum(N2 * ai * N2x * self.wi)

            K1 = np.array([[k11, k12], [k21, k22]])

            k11 = np.sum(N1x * N1x * self.wi)
            k12 = np.sum(N1x * N2x * self.wi)
            k21 = np.sum(N2x * N1x * self.wi)
            k22 = np.sum(N2x * N2x * self.wi)

            K2 = 1 / self.Re * np.array([[k11, k12], [k21, k22]])

            K_e += K1 + K2

            # ASSEMBLY LOCAL RHS
            f1 = np.sum(N1 * fi * self.wi)
            f2 = np.sum(N2 * fi * self.wi)

            F_e = np.array([[f1], [f2]])

            f1 = np.sum(N1 * ubarni * self.wi)
            f2 = np.sum(N2 * ubarni * self.wi)

            F_dt = 1 / self.dt * np.array([[f1], [f2]])

            F_e += F_dt

            if self.sgs[e] in ('tau', 'tau_supg', 'tau_inf', 'tau_constant_a', 'tau_local', 'shakib'):

                # (aw)_x
                q1 = N1 * ai_x + N1x * ai
                q2 = N2 * ai_x + N2x * ai

                k11 = np.sum(q1 * tau_e * ai * N1x * self.wi)
                k12 = np.sum(q1 * tau_e * ai * N2x * self.wi)
                k21 = np.sum(q2 * tau_e * ai * N1x * self.wi)
                k22 = np.sum(q2 * tau_e * ai * N2x * self.wi)

                K3 = np.array([[k11, k12], [k21, k22]])

                K_e += K3

                # Stabilization contribution from forcing
                f1 = np.sum(q1 * tau_e * fi * self.wi)
                f2 = np.sum(q2 * tau_e * fi * self.wi)

                F3 = np.array([[f1], [f2]])

                F_e += F3

                # Time derivative contribution to stabilization matrix
                k11 = np.sum(q1 * tau_e * N1 * self.wi)
                k12 = np.sum(q1 * tau_e * N2 * self.wi)
                k21 = np.sum(q2 * tau_e * N1 * self.wi)
                k22 = np.sum(q2 * tau_e * N2 * self.wi)

                K_tau_dt = 1 / self.dt * np.array([
                    [k11, k12],
                    [k21, k22]
                ])

                K_e += K_tau_dt

                # Previous-time-step contribution to stabilization RHS
                f1 = np.sum(q1 * tau_e * ubarni * self.wi)
                f2 = np.sum(q2 * tau_e * ubarni * self.wi)

                F_tau_dt = 1 / self.dt * np.array([[f1], [f2]])

                F_e += F_tau_dt

            elif self.sgs[e] == 'uprime':

                # global position Gauss. Quad. Eval. points for SGS term
                x_sgs = (self.h * self.epsi_sgs + XA1 + XA2) / 2
    
                # value of shape functions at those points
                N1_sgs, N2_sgs = shape(x_sgs, XA1, XA2)                
                N1x_sgs, N2x_sgs = der_shape(self.h, self.Q_sgs)

                # find the index of the small-scale elements corresponding to
                # the GQ points
                idx = np.floor((x_sgs - XA1) / self.hf).astype('int')

                # grid points of the fine-scale elements
                XA1f = XA1 + self.xx[idx]
                XA2f = XA1 + self.xx[idx + 1]

                # compute small-scale shape functions over the (different)
                # small-scale elements
                N1f_sgs, N2f_sgs = shape(x_sgs, XA1f, XA2f)
                N1xf_sgs, N2xf_sgs = der_shape(self.hf, self.Q_sgs)

                uprime_i = N1f_sgs * self.uprime[e][idx] + N2f_sgs * self.uprime[e][idx + 1]

                ai_sgs = N1f_sgs * self.a_e[e][idx] + N2f_sgs * self.a_e[e][idx + 1]
                ai_x_sgs = N1xf_sgs * self.a_e[e][idx] + N2xf_sgs * self.a_e[e][idx + 1]
   
                f1 = np.sum((N1_sgs * ai_x_sgs + N1x_sgs * ai_sgs) * uprime_i * self.wi_sgs)
                f2 = np.sum((N2_sgs * ai_x_sgs + N2x_sgs * ai_sgs) * uprime_i * self.wi_sgs)
                F1 = np.array([[f1], [f2]])

                F_e += F1

                # # find the index of the small-scale elements corresponding to
                # # the GQ points
                # idx = np.floor((x - XA1) / self.hf).astype('int')

                # # grid points of the fine-scale elements
                # XA1f = XA1 + self.xx[idx]
                # XA2f = XA1 + self.xx[idx + 1]

                # # compute small-scale shape functions over the (different)
                # # small-scale elements
                # N1f, N2f = shape(x, XA1f, XA2f)
                # N1fx, N2fx = der_shape(self.hf, self.Q)

                # uprime_i = N1f * self.uprime[e][idx] + N2f * self.uprime[e][idx + 1]
                # uprimex_i = N1fx * self.uprime[e][idx] + N2fx * self.uprime[e][idx + 1]

                # f1 = np.sum((N1 * ai_x + N1x * ai) * uprime_i * self.wi)
                # f2 = np.sum((N2 * ai_x + N2x * ai) * uprime_i * self.wi)
                # F1 = np.array([[f1], [f2]])

                # f1 = np.sum(N1x * uprimex_i * self.wi)
                # f2 = np.sum(N2x * uprimex_i * self.wi)
                # F2 = np.array([[f1], [f2]])

                # F_e += F1 #- 1/self.Re * F2

            elif self.sgs[e] == 'utilde_prime':

                u0 = 0.5 * (self.uprime[e][0] + self.uprime[e][-1])
                u1 = 0.5 * (self.uprime[e][-1] - self.uprime[e][0])

                uprime_i = u0 + u1 * self.epsi

                f1 = np.sum((N1 * ai_x + N1x * ai) * uprime_i * self.wi)
                f2 = np.sum((N2 * ai_x + N2x * ai) * uprime_i * self.wi)
                
                F_e += np.array([[f1], [f2]])

            # global assembly
            if e > 0 and e < self.nel - 1:

                K[e, e] += K_e[0, 0]
                K[e, e + 1] += K_e[0, 1]
                K[e + 1, e] += K_e[1, 0]
                K[e + 1, e + 1] += K_e[1, 1]

                F[e] += F_e[0]
                F[e + 1] += F_e[1]

            elif e == 0:

                K[e, e] = 1
                K[e, e + 1] = 0
                K[e + 1, e] += K_e[1, 0]
                K[e + 1, e + 1] += K_e[1, 1]

                F[e] = 0
                F[e + 1] += F_e[1]

            else:

                K[e, e] += K_e[0, 0]
                K[e, e + 1] += K_e[0, 1]
                K[e + 1, e] = 0
                K[e + 1, e + 1] = 1

                F[e] += F_e[0]
                F[e + 1] = 0

        return K, F

    def lse_solve(self, ubarn):
        """
        Solve the Burgers' problem

        Returns
        -------
        ubar, array, size (nel + 1, )
            The solution u_bar

        """

        # print("Computing LSE solution....")

        self.ubarn = ubarn
        K, F = self.lse_assembly(ubarn)
        ubar = np.linalg.solve(K, F)
        self.ubar = ubar.flatten()

        return ubar

    def get_uprime(self, a_e, dudt=0, method = 'analytic', return_Ge = False):
        """
        Get the tau value and u' for the element with advection velocity a_e.

        Parameters
        ----------
        a_e : array, shape (p,)
            The advection velocity over a given element.

        Returns
        -------
        tau : float
            The tau value.

        uprime : array shape (p,)
            The small-scale velocity profile u'

        """

        # large-scale residual: u(x) * du_bar/dt - f
        du = a_e[-1] - a_e[0]
        R = dudt + du / self.h * a_e - 1

        if method == 'analytic':
            G_e = self.Ge_analytic(a_e).real
        elif method == 'constant_a':
            G_e = self.Ge_constant_a(a_e)
            R = dudt + du / self.h * np.mean(a_e) - 1
        else:
            G_e = self.Ge_quad(a_e)

        # compute small-scale velocity
        # uprime = np.zeros(self.p)
        # for i in range(self.p):
        #     uprime[i] = -trapezoid(R * G_e[:, i], self.xx)

        uprime = -trapezoid(R * G_e.T, self.xx)

        if return_Ge:
            return uprime, G_e
        else:
            return uprime

    def get_utilde_prime(self, a_e, dudt=0):
        """
        Get the (linear) closure-equivalent small-scale approximation that
        generates the same closure term as the (linear advection) u'.

        Parameters
        ----------
        a_e : array, shape (p,)
            The advection velocity over a given element.
    
        dudt : array. shape (p,), optional
            The large-scale time derivative over the element. The default is 0.

        Returns
        -------
        utilde_prime: array, shape (p,)
            The linear closure-equivalent small-scale approximation.

        """

        # large-scale residual: u(x) * du_bar/dt - f
        du = a_e[-1] - a_e[0]
        R = dudt + du / self.h * a_e - 1
        # the coefficient such that R = r_0 + r_1 * basis
        r_0 = (R[-1] + R[0]) / 2
        r_1 = (R[-1] - R[0]) / 2

        # get the orthogonal projection coefficients of G_e
        _, tau_00, tau_10, tau_01, tau_11 = self.get_tau_xy(a_e)

        x = self.xx
        h = self.h

        # Orthogonal basis
        basis = 2 * x / h - 1

        u_0 = -h * (tau_00 * r_0 + tau_10 * r_1 / 3)
        u_1 = -h * (tau_01 * r_0 + tau_11 * r_1 / 3)
        utilde_prime = u_0 + u_1 * basis

        return utilde_prime

    def get_tau(self, a_e, **kwargs):
        """
        Get tau by numerically integrating the analytic linear-advection
        element Green's function.

        Parameters
        ----------
        a_e : array (p, )
            1D advection velocity over the element

        Returns
        -------
        tau : float
            The value of tau.

        """

        Ge = self.Ge_analytic(a_e, **kwargs)
        tau = trapezoid(trapezoid(Ge, self.xx), self.xx) / self.h
        return tau.real

    def get_tau_xy(self, a_e):       
        """
        Orthogonal projection of G_e onto P_1(x) x P_1(y).

        Parameters
        ----------
        a_e : array, shape (p,)
            The advection velocity over a given element.

        Returns
        -------

        tau_xy : array, shape(p,p)
            The orthogonal projection of G_e(x,y)

        tau_00, tau_10, tau_01, tau_11: float
            The 4 orthogonal projection coefficients

        """

        Ge = self.Ge_analytic(a_e).real

        x = self.xx
        h = self.h

        # Orthogonal basis
        basis = 2 * x / h - 1
    
        # First and second coordinates
        bx = basis[:, None]  # (p, 1)
        by = basis[None, :]  # (1, p)
    
        # Double integration
        def integrate2(f):
            return trapezoid(
                trapezoid(f, x, axis=1),
                x, axis=0
            )

        # Orthogonal projection coefficients
        tau_00 = integrate2(Ge) / h**2
        tau_10 = integrate2(Ge * bx) / (h**2 / 3)
        tau_01 = integrate2(Ge * by) / (h**2 / 3)
        tau_11 = integrate2(Ge * bx * by) / (h**2 / 9)

        # Generalized stabilization parameter
        tau_xy = (
            tau_00
            + tau_10 * bx
            + tau_01 * by
            + tau_11 * bx * by
        )

        return tau_xy, tau_00, tau_10, tau_01, tau_11    

    def get_tau_quad(self, a_e):
        """
        Compute the value of tau by integrating over int Ge(x, y) dy.
        Integration is done with the trapzoidal rule.

        Parameters
        ----------
        a_e : array
            The advection velocity of the element.

        Returns
        -------
        tau : float
            The value of tau.

        """

        intGedy = np.zeros([self.p])
        for i in range(1, self.p):
            intGedy[i] = self.int_Ge_dy(a_e, self.xx[i])
        tau = trapezoid(intGedy, self.xx) / self.h

        return tau
        # tau_t = self.dt ** 2 / (2 * self.h)
        # return 1 / (np.sqrt((1 / tau) ** 2 + (1 / tau_t) ** 2))

        return tau

    def get_tau_shakib(self, a_e):
        """
        Compute tau via the method proposed by:

        F. Shakib, T.J.R. Hughes, and Z. Johan.
        A new finite element formulation for computational fluid dynamics: 
        X. The compressible Euler and Navier-Stokes equations. Computer
        Methods in Applied Mechanics and Engineering, 89(1-3):141–219, 1991.

        Parameters
        ----------
        a_e : array
            The advection velocity of the element.

        Returns
        -------
        tau : float
            The value of tau.

        """
        mean_a = np.mean(a_e)
        tau = ((2 * mean_a / self.h) ** 2 + (4 / (self.Re * self.h ** 2)) ** 2) ** -0.5
        return tau

    def get_tau_constant_a(self, a_e):
        """
        The value of tau when the advection velocity is elementwise constant.

        Source: Equation (95) of:

            Hughes, Thomas JR, et al. "The variational multiscale method — 
            a paradigm for computational mechanics."
            Computer methods in applied mechanics and engineering
            166.1-2 (1998): 3-24.

        Parameters
        ----------
        a_e : array
            The advection velocity of the element. The mean of this array
            will be taken as the elementwise constant advection velocity.

        Returns
        -------
        tau : float
            The value of tau.

        """

        mean_a = np.mean(a_e)
        k = 1 / self.Re
        # mesh peclet number
        mesh_Pe  = mean_a * self.h / (2 * k)
        # Equation (95) of Hughes 1998
        tau = self.h / (2 * mean_a) * (1 / np.tanh(mesh_Pe) - 1 / mesh_Pe)
        return tau

    def get_tau_supg(self, a_e):
        """
        The value of tau when the advection velocity is elementwise constant,
        and the high-Re limit is taken.

        Source: Equation (95) of:

            Hughes, Thomas JR, et al. "The variational multiscale method — 
            a paradigm for computational mechanics."
            Computer methods in applied mechanics and engineering
            166.1-2 (1998): 3-24.

        Parameters
        ----------
        a_e : array
            The advection velocity of the element. The mean of this array
            will be taken as the elementwise constant advection velocity.

        Returns
        -------
        tau : float
            The value of tau.
       """

        mean_a = np.mean(a_e)
        tau = self.h / (2 * mean_a)
        return tau

    def get_tau_inf(self, a_e):
        """
        The high-Reynolds asymptotic limit of linear-advection tau.

        Note: this implementation assumes u > 0.

        Parameters
        ----------
        a_e : array
            The advection velocity of the element. The mean of this array
            will be taken as the elementwise constant advection velocity.

        Returns
        -------
        tau : float
            The value of tau.

        """

        u_e = a_e[-1]
        u_em1 = a_e[0]
        du = u_e - u_em1

        # values that are numerically zero, yet negative break the implementation
        # dirty fix: use very small cutoff to zero
        if np.abs(u_e) < 1e-12: u_e = 0
        if np.abs(u_em1) < 1e-12: u_em1 = 0
    
        if u_em1 > 0 and u_e > 0:
            # this is the formula for u > 0
            tau = self.h / du ** 2 * (u_e * np.log(u_e / u_em1) - du)
        elif u_e == 0:
            tau = self.h / u_em1
        elif u_em1 == 0:
            tau = self.h / u_e

        return tau

    def get_tau_local(self, e):
        """
        Use the linear-advection tau in the boundary elements,
        and the high-Re result elsewhere.

        Parameters
        ----------
        e : integer
            The element number.

        Returns
        -------
        tau : float
            The stabilization parameter tau of element e.

        """

        if e < 1 or e > self.nel - 2:
            tau = self.get_tau(self.a_e[e])
            return tau
        else:
            tau = self.get_tau_inf(self.a_e[e])
            return tau

    def int_Ge_dy(self, a_e, x):
        """
        Evaluate f(x) = integrate(Ge(x, y),  y = 0..h).

        Parameters
        ----------
        a_e : array (p, )
            1D advection velocity over the element
        x : float
            x location at which to evaluate int Ge(x,y) dy.

        Returns
        -------
        
        intGedy_x : float
            The value of f(x) = integrate(Ge(x, y),  y = 0..h)

        """

        # index of y in xx
        idx_x = np.where(self.xx == x)[0][0]

        # grid from 0 to y
        xx_0x = self.xx[0: idx_x + 1]
        # grid from h to y
        xx_hx = self.xx[-1:idx_x - 1:-1]

        integrand_hs = np.zeros(xx_hx.size)
        integrand_0x = np.zeros(xx_0x.size)
        du = a_e[-1] - a_e[0]

        for i in range(xx_hx.size):
            integrand_hs[i] = self.int_factor(a_e, self.h, xx_hx[i])

        for i in range(xx_0x.size):
            integrand_0x[i] = self.int_factor(a_e, 0, xx_0x[i])

        if xx_hx.size > 0:
            num1 = -trapezoid(integrand_hs, xx_hx)
            denom1 = -trapezoid(integrand_hs, xx_hx) * self.int_factor(a_e, 0, x)
        else:
            num1 = 0
            denom1 = 0

        if xx_0x.size > 0:
            num2 = trapezoid(integrand_0x, xx_0x)
            denom2 = trapezoid(integrand_0x, xx_0x) * self.int_factor(a_e, self.h, x)
        else:
            num2 = 0
            denom2 = 0

        denom = denom1 + denom2

        intGedy_x = ((num1 + num2) / denom - 1) * self.h / du

        return intGedy_x

    def tau_analytic(self, a_e, dps = 400):
        """
        Use a closed form analytic expression to compute tau. This is 
        numerically unstable, and requires the use of mpmath for
        high numerical precision.
        
        Parameters
        ----------
        a_e : array
            The advection velocity over an element.
        dps : int, optional
            The number of decimal places to which we want precision.
            The default is 400, which works when Re = 600.

        Returns
        -------
        float
            The value of tau.

        """

        mp.mp.dps=dps

        u_e = mp.mpf(a_e[-1])
        u_em1 = mp.mpf(a_e[0])
        du = u_e - u_em1

        gamma = mp.sqrt(-self.Re * self.h / (2 * du))

        v_e = gamma * a_e[-1]
        v_em1 = gamma * a_e[0]

        constant_factor = self.h / (gamma * du ** 2 * mp.sqrt(mp.pi) * \
                                    (mp.erf(v_e) - mp.erf(v_em1)))

        term1 = (mp.exp(-v_e ** 2) - mp.exp(-v_em1 ** 2)) * \
                (v_e ** 2 * mp.hyp2f2(1, 1, 3/2, 2, v_e ** 2) - v_em1 ** 2 *
                 mp.hyp2f2(1, 1, 3/2, 2, v_em1 ** 2))
        term2 = mp.pi / 2 * (mp.erf(v_em1) * mp.exp(-v_e ** 2) - mp.erf(v_e) * \
                             mp.exp(- v_em1 ** 2)) * (mp.erfi(v_e) - mp.erfi(v_em1))
        term3 = self.h/du

        tau = constant_factor * (term1 - term2) - term3

        return float(tau.real)

    def Ge_analytic(self, a_e, e = -1, v_max = 5):
        """
        Compute the element Green's function for an elementwise linear
        advection velocity, using the exact analytic expression.

        Note that this can become unstable for values of v = gamma * a > 25.

        Parameters
        ----------
        a_e : array, shape (p, )
            The linear advection velocity over an element.

        Returns
        -------
        Ge : array, shape (p, p)
            The element Green's function.

        """

        # gamma and v = gamma * a_e
        du = a_e[-1] - a_e[0]
        # use emath, np.sqrt doesn't handle complex numbers well
        gamma = np.emath.sqrt(-self.Re * self.h / (2 * du))
        v = gamma * a_e
        v_em1 = v[0]
        v_e = v[-1]
        v_abs = np.sqrt(v * np.conj(v)).real

        if np.min(v_abs) > v_max:
            return self.Ge_asymp(a_e, e)
        try:
            # warnings.filterwarnings("error")

            # the C_e C_{e-1} coefficients
            C_em1 = (erfc(v) - erfc(v_em1)) / (erfc(v_e) - erfc(v_em1))
            C_em1 = C_em1.reshape([-1, 1])
            C_e = (erfc(v) - erfc(v_e)) / (erfc(v_e) - erfc(v_em1))
            C_e = C_e.reshape([-1, 1])
            # exp(v^2)
            expv2 = np.exp(v ** 2).reshape([-1, 1])
    
            # the constant factor of the Green's function
            const = gamma * np.sqrt(np.pi) * (erf(v_e) - erf(v_em1))
            # Ge for x <= y
            Ge1 = const * np.dot(C_e, (C_em1 * expv2).T)
            Ge1[self.idx_x_gt_y] = 0.
        
            # Ge for x > y
            Ge2 = const * np.dot(C_em1, (C_e * expv2).T)
            Ge2[self.idx_x_lt_y] = 0.
            # warnings.resetwarnings()
        except RuntimeWarning:
            print(v)
            print('element', e)
            import sys; sys.exit()

        Ge = Ge1 + Ge2

        return Ge.T
    
    def _Ge_analytic(self, a_e, v_max = 5, **kwargs):
        """
        Compute the element Green's function for an elementwise linear
        advection velocity, using the exact analytic expression.

        Note that this can become unstable for values of v = gamma * a > 25.

        Parameters
        ----------
        a_e : array, shape (p, )
            The linear advection velocity over an element.

        Returns
        -------
        Ge : array, shape (p, p)
            The element Green's function.

        """

        # gamma and v = gamma * a_e
        du = a_e[-1] - a_e[0]
        # use emath, np.sqrt doesn't handle complex numbers well
        gamma = np.emath.sqrt(-self.Re * self.h / (2 * du))
        v = gamma * a_e
        v_em1 = v[0]
        v_e = v[-1]
        V_max = np.max(np.sqrt(v * np.conj(v))).real

        if V_max > v_max:
            return self.Ge_asymp(a_e)

        # print('e = ', kwargs['e'])
        # the C_e C_{e-1} coefficients
        C_em1 = (erf(v) - erf(v_em1)) / (erf(v_e) - erf(v_em1))
        C_em1 = C_em1.reshape([-1, 1])
        C_e = (erf(v) - erf(v_e)) / (erf(v_e) - erf(v_em1))
        C_e = C_e.reshape([-1, 1])
        # exp(v^2)
        expv2 = np.exp(v ** 2).reshape([-1, 1])

        # the constant factor of the Green's function
        const = gamma * np.sqrt(np.pi) * (erf(v_e) - erf(v_em1))
        # Ge for x <= y
        Ge1 = const * np.dot(C_e, (C_em1 * expv2).T)
        Ge1[self.idx_x_gt_y] = 0.
    
        # Ge for x > y
        Ge2 = const * np.dot(C_em1, (C_e * expv2).T)
        Ge2[self.idx_x_lt_y] = 0.

        Ge = Ge1 + Ge2

        return Ge.T

    def _Ge_asymp(self, a_e, n_terms = 2):
        """
        Compute the element Green's function for an elementwise linear
        advection velocity, using the asymptotic expansion (only valid
        if |v| >> 0)

        Parameters
        ----------
        a_e : array, shape (p, )
            The linear advection velocity over an element.

        Returns
        -------
        Ge_asymp : array, shape (p, p)
            The aymptotic approximation of the element Green's function.

        """

        du = a_e[-1] - a_e[0]
        # use emath, np.sqrt doesn't handle complex numbers well
        gamma = np.emath.sqrt(-self.Re * self.h / (2 * du))
        v_em1 = gamma * a_e[0]
        v_e = gamma * a_e[-1]
        v = gamma * a_e

        Ge1 = gamma * np.dot(_g(v_e, v, n_terms).reshape([-1,1]), 
                             _g(v, v_em1, n_terms).reshape([1, -1])) / _g(v_e, v_em1, n_terms)
        Ge1[self.idx_x_gt_y] = 0.

        Ge2 = -gamma * np.dot(_g(v_em1, v, n_terms).reshape([-1,1]), 
                              _g(v, v_e, n_terms).reshape([1, -1])) / _g(v_em1, v_e, n_terms)
        Ge2[self.idx_x_lt_y] = 0.

        Ge_asymp = Ge1 + Ge2

        return Ge_asymp.T

    def Ge_asymp(self, a_e, e):
        """
        Asymptotic element Green's function for linear advection.
    
        Exploits separability on either side of x = y.
        Only evaluates products on their valid triangular regions.
        """
    
        du = a_e[-1] - a_e[0]
    
        if du == 0:
            raise ValueError("Constant advection requires a separate formula.")
    
        gamma = np.emath.sqrt(-self.Re * self.h / (2 * du))
    
        v = gamma * a_e
        v_em1, v_e = v[0], v[-1]
    
        p = len(v)
    
        # Convert _g output explicitly to a scalar
        def g(a, b):
            return np.asarray(_g(a, b, e)[0][0]).item()
    
        # Denominators
        den_upper = g(v_e, v_em1)
        den_lower = g(v_em1, v_e)
    
        # Precompute all one-dimensional factors
        g_x_em1 = np.array([g(vx, v_em1) for vx in v])
        g_e_y   = np.array([g(v_e, vy) for vy in v])
    
        g_x_e   = np.array([g(vx, v_e) for vx in v])
        g_em1_y = np.array([g(v_em1, vy) for vy in v])
    
        # Allocate Green's-function matrix
        G = np.empty((p, p), dtype=float)
    
        # Upper triangle: x <= y
        i, j = np.triu_indices(p)
    
        G[i, j] = (
            gamma * g_x_em1[i] * g_e_y[j] / den_upper
        ).real
    
        # Lower triangle: x > y
        i, j = np.tril_indices(p, k=-1)
    
        G[i, j] = (
            -gamma * g_x_e[i] * g_em1_y[j] / den_lower
        ).real
    
        return G

    def Ge_quad(self, a_e):
        """
        Compute the element Green's function Ge(x, y), using the 
        advection velocity a.

        Parameters
        ----------
        a_e : array, shape (p,)
            The advection velocity over a given element.

        Returns
        -------
        Ge : array, shape (p, p)
            The element Green's function.

        """

        if a_e.ndim == 2:
            a_e = a_e.flatten()

        Ge = np.zeros([self.p, self.p])

        for i in range(1, self.xx.size - 1):
            y = self.xx[i]
            ge = self._Ge_quad_y(a_e, y)
            Ge[:, i] = ge

        return Ge

    def _Ge_quad_y(self, u_n, y):
        """
        Exact element Green's function for steady-state linearized Burgers
        for fixed y.

        Parameters
        ----------
        u_n : array
            1D velocity of the previous time step.
        y : float
            Location dummy variable.

        Returns
        -------
        ge : array
            Element Green's function G_e(x,y) with fixed y.

        """

        # number of points used in mesh
        N = u_n.size

        # index of y in xx
        idx_y = np.where(self.xx == y)[0][0]

        # grid from 0 to y
        xx_0y = self.xx[0: idx_y + 1]
        # grid from h to y
        xx_hy = self.xx[-1:idx_y - 1:-1]

        C1, C2 = self.calc_coef(u_n, y, xx_0y, xx_hy)

        # integrand of ge for 0<x<y
        integrand_hs = np.zeros(N)
        # integrand of ge for 0<x<y
        integrand_0y = np.zeros(N)

        for i in range(xx_0y.size):
            integrand_0y[i] = self.int_factor(u_n, 0, xx_0y[i])

        for i in range(xx_hy.size):
            integrand_hs[i] = self.int_factor(u_n, self.h, xx_hy[i])

        # calc. ge on both domains
        ge_0y = np.zeros(xx_0y.size)
        ge_yh = np.zeros(xx_hy.size)

        for i in range(1, xx_0y.size):
            ge_0y[i] = -self.Re * C1 * trapezoid(integrand_0y[0:i + 1], xx_0y[0:i + 1]
                                        ) / self.int_factor(u_n, 0, xx_0y[i])

        for i in range(1, xx_hy.size):
            ge_yh[i] = -self.Re * C2 * trapezoid(integrand_hs[0:i + 1], xx_hy[0:i + 1]
                                        ) / self.int_factor(u_n, self.h, xx_hy[i])

        # concatenate the two sections together
        ge = np.zeros(N)
        ge[0:idx_y + 1] = ge_0y
        ge[idx_y - 1:-1] = np.flipud(ge_yh)

        return ge

    def Ge_constant_a(self, a_e):
        """
        Compute the element Green's function Ge(x, y), using the 
        elementwise constant advection velocity a.

        Parameters
        ----------
        a_e : array, shape (p,)
            The advection velocity over a given element.

        Returns
        -------
        Ge : array, shape (p, p)
            The element Green's function.

        """

        a = np.mean(a_e)
        k = 1 / self.Re
        h = self.h

        const = -1 / a * (np.exp(a * h / k) - 1)

        Cem1 = lambda x : (np.exp(a * x / k) - 1) / (np.exp(a * h / k) - 1)
        Ce = lambda x : (np.exp(a * x / k) - np.exp(a * h / k)) / (np.exp(a * h / k) - 1)

        Ge = np.zeros([self.p, self.p])

        for i, x in enumerate(self.xx):
            for j, y in enumerate(self.xx):
                if x <= y:
                    Ge[j, i] = const * Ce(y) * Cem1(x) * np.exp(- a * x / k)
                else:
                    Ge[j, i] = const * Cem1(y) * Ce(x) * np.exp(- a * x / k)

        return Ge.T

    def int_factor_trapezoid(self, u, a, b):
        """
        Integrating factor mu = exp(Re * int u dx), computed using the
        trapezoidal rule

        Parameters
        ----------
        u : array
            1D velocity vector in the element.
        a : float
            Left integration boundary.
        b : float
            right integration boundary.

        Returns
        -------
        mu : float
            Value integrating factor.

        """

        # find spatial indices of a and b in xx
        idx_a = np.where(self.xx == a)[0][0]
        idx_b = np.where(self.xx == b)[0][0]

        # compute integrating factor
        if a < b:
            # ascending order
            idx = range(idx_a, idx_b + 1)
            mu = np.exp(self.Re * trapezoid(u[idx], self.xx[idx]))
        elif a > b:
            # descending order
            idx = range(idx_a, idx_b - 1, -1)
            mu = np.exp(self.Re * trapezoid(u[idx], self.xx[idx]))
        # if a = b
        else:
            mu = 1

        return mu

    def int_factor_lin(self, a_e, a, b):
        """
        Integrating factor mu = exp(Re * int u dx), computed using an
        analyic expression. Only valid if u is elementwise linear.

        Parameters
        ----------
        u : array
            1D velocity vector in the element.
        a : float
            Left integration boundary.
        b : float
            right integration boundary.

        Returns
        -------
        mu : float
            Value integrating factor.

        """

        u_em1 = a_e[0]
        u_e = a_e[-1]
        du = u_e - u_em1

        if du > 0:
            gamma = np.sqrt(self.Re * self.h / (2 * du)) * 1j
        else:
            gamma = np.sqrt(-self.Re * self.h / (2 * du))

        # find spatial indices of a and b in xx
        idx_a = np.where(self.xx == a)[0][0]
        idx_b = np.where(self.xx == b)[0][0]

        if a != b:
            v_a = gamma * a_e[idx_a]
            v_b = gamma * a_e[idx_b]
            mu = np.exp(v_a ** 2 - v_b ** 2).real
        else:
            mu = 1.

        return mu

    def calc_coef(self, u_n, y, xx_0y, xx_hy):
        """
        C_1 and C_2 coefficients of the element Green's function

        Parameters
        ----------
        u_n : array
            1D velocity of the previous time step.
        y : float
            Location dummy variable.
        xx_0y : array
            1D grid from 0 to y.
        xx_hy : array
            1d grid from h to y.

        Returns
        -------
        C1 : float
            coefficient C_1(y).
        C2 : float
            coefficient C_2(y).

        """

        integrand_hs = np.zeros(xx_hy.size)
        integrand_0y = np.zeros(xx_0y.size)

        for i in range(xx_hy.size):
            integrand_hs[i] = self.int_factor(u_n, self.h, xx_hy[i])

        for i in range(xx_0y.size):
            integrand_0y[i] = self.int_factor(u_n, 0, xx_0y[i])

        if xx_hy.size > 1:
            nomC1 = trapezoid(integrand_hs, xx_hy) * self.int_factor(u_n, 0, y)
            denom1 = -trapezoid(integrand_hs, xx_hy) * self.int_factor(u_n, 0, y)
        else:
            nomC1 = 0
            denom1 = 0

        if xx_0y.size > 1:
            nomC2 = trapezoid(integrand_0y, xx_0y) * self.int_factor(u_n, self.h, y)
            denom2 = trapezoid(integrand_0y, xx_0y) * self.int_factor(u_n, self.h, y)
        else:
            nomC2 = 0
            denom2 = 0

        denom = denom1 + denom2

        C1 = nomC1 / denom
        C2 = nomC2 / denom

        return C1, C2

    def energy_spectrum(self, u, **kwargs):
        """
        Plot the energy spectrum of u

        Parameters
        ----------
        u : array
            Velocity.
        **kwargs 
            If 'fig' is a kwarg, use kwargs['fig'] to plot the results on.

        Returns
        -------
        fig : plt.figure
            The Matplotlib figure handle.

        """

        u = u.flatten()
        N = u.size

        k = np.fft.fftfreq(N) * N
        k = k.astype('int')
        u_hat = np.fft.fft(u)

        E_hat = 0.5 * u_hat * np.conjugate(u_hat) / N ** 2

        k_max = np.max(k)

        # wavenumber 0,1,2,...,k_max
        spectrum = E_hat[0:k_max + 1]
        # wavenumbers -1,2-,...,-k_max
        spectrum[1:] += E_hat[k_max + 1:][-1::-1]

        if 'fig' not in kwargs:
            fig = plt.figure()
            ax = fig.add_subplot(111, yscale='log', xscale='log', xlabel = 'k', 
                                 ylabel = 'spectral energy E(k)')
        else:
            fig = kwargs['fig']
            ax = plt.gca()

        ax.plot(spectrum)
        ax.spines['top'].set_visible(False)
        ax.spines['top'].set_visible(False)

        plt.tight_layout()

        print('E = %.4f' % (np.sum(E_hat), ))

        return fig


    def plot_v(self):
        """
        Plot the maginitude of v over each element

        Returns
        -------
        fig : matplotlib figure handle
            The v figure.

        """

        fig = plt.figure()
        ax = fig.add_subplot(111)

        for e in range(self.nel):
            du = self.ubar[e+1] - self.ubar[e]
            gamma = np.emath.sqrt(-self.Re * self.h / (2 * du))
            x = np.array([e * self.h, (e + 1) * self.h])
            v = gamma * np.array([self.ubar[e], self.ubar[e + 1]])
            abs_v = np.sqrt(v * np.conj(v))
            ax.plot(x, abs_v.real, color = 'dodgerblue')

        plt.xlabel(r'$x$', fontsize=12)
        plt.ylabel(r'$|v|$', fontsize=12)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()

        return fig

    def plot_coefs(self, **kwargs):
        """
        Plot the C_{e-1}, C_{e} coefficients over each element.

        Returns
        -------
        fig : Matplotlib figure
            The figure handle.

        """
        
        if 'fig' in kwargs:
            fig = kwargs['fig']
            ax = fig.gca()
        else:
            fig = plt.figure(figsize=[10, 5])
            ax = fig.add_subplot(111, xlim=[0,1])

        lbl = kwargs.get('lbl', [r"$C_{e-1}$", r"$C_{e}$"])
        marker = kwargs.get('marker', '-')

        for e in tqdm(range(self.nel)):

            XA1 = e * self.h
            # global position
            xx = self.xx + XA1

            C_em1, C_e = np.zeros([self.p]), np.zeros([self.p])
            C_e[0] = -1

            for idx in range(1, self.p):
                y = self.xx[idx]
                # index of y in xx
                idx_y = np.where(self.xx == y)[0][0]

                # grid from 0 to y
                xx_0y = self.xx[0: idx_y + 1]
                # grid from h to y
                xx_hy = self.xx[-1:idx_y - 1:-1]

                C_e[idx], C_em1[idx] = self.calc_coef(self.a_e[e], y, xx_0y, xx_hy)

            ax.plot(xx, C_em1, marker, color='dodgerblue', label=lbl[0])
            ax.plot(xx, C_e, marker, color='salmon', label=lbl[1])

        ax.plot(self.X, np.zeros(self.X.size), '.', color='salmon')
        ax.set_xlabel(r'$y$', fontsize=12)

        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = OrderedDict(zip(labels, handles))
        plt.legend(by_label.values(), by_label.keys(), frameon=True,
                   framealpha=1.0, draggable=True, fontsize=16,
                   edgecolor='w', loc=0)

        ax.spines['top'].set_visible(False)
        ax.spines['top'].set_visible(False)

        plt.tight_layout()

        return fig

    def plot_uprime(self, **kwargs):
        """
        Plot the u' solution over each element.

        Returns
        -------
        fig : Matplotlib figure
            The figure handle.

        """

        fig = plt.figure(figsize=[5, 5])

        ax = fig.add_subplot(111, xlim=[0,1])
        
        lbl = kwargs.get('lbl', '$u\'$')

        for e in range(self.nel):
            ax.plot(np.linspace(self.X[e], self.X[e+1], self.p),
                    self.uprime[e], color='dodgerblue', label=lbl)

        ax.plot(self.X, np.zeros(self.X.size), '.', color='salmon')
        ax.set_xlabel(r'$x$', fontsize=12)

        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = OrderedDict(zip(labels, handles))
        plt.legend(by_label.values(), by_label.keys())

        # plt.tight_layout()

        return fig

    def plot_grid(self, Q=100, plot_small = False):
        """
        Plot the FE grid and shape functions.

        Parameters
        ----------
        Q : int, optional
            Number of (quadrature) points per element used to plot
            the shape functions. The default is 100.
        
        plot_small : boolean, optional
            Also plot the small-scale shape functions. Default is False.

        Returns
        -------
        fig : matplolib figure object
            The figure handle.

        """

        epsi, _ = np.polynomial.legendre.leggauss(Q)
        N1 = 0.5 * (1 - epsi)
        N2 = 0.5 * (1 + epsi)

        fig = plt.figure()
        ax = fig.add_subplot(111, xlabel='x')

        for e in range(self.nel):

            # CALCULATE VALUES SHAPE FUNCTIONS
            XA1 = e * self.h
            XA2 = (e + 1) * self.h

            # global position Gauss. Quad. Eval. points
            x = (self.h * epsi + XA1 + XA2) / 2

            ax.plot(x, N1, color = 'dodgerblue')
            ax.plot(x, N2, color = 'dodgerblue')

            if plot_small:

                # find the index of the small-scale elements corresponding to
                # the GQ points
                idx = np.floor((x - XA1) / self.hf).astype('int')

                # grid points of the fine-scale elements
                XA1f = XA1 + self.xx[idx]
                XA2f = XA1 + self.xx[idx + 1]

                # compute small-scale shape functions over the (different)
                # small-scale elements
                N1f, N2f = shape(x, XA1f, XA2f)

                # plot small-scale shape functions
                ax.plot(x, N1f, '+', color='salmon')
                ax.plot(x, N2f, '+', color='salmon')

        ax.plot(self.X, np.zeros(self.X.size), 'o', color='salmon')
        ax.spines['top'].set_visible(False)
        ax.spines['top'].set_visible(False)
        plt.tight_layout()

        return fig

def der_shape(h, Q):
    """
    Derivatives of linear shape functions

    Parameters
    ----------
    h : float
        Element size.
    Q : int
        Number of GQ points.

    Returns
    -------
    N1x, N2x
        The derivatives of shape functions N1(x) and N2(x)

    """
    N1x = -1 / h * np.ones(Q)
    N2x = 1 / h * np.ones(Q)

    return N1x, N2x


def shape(x, XA1, XA2):
    """
    Linear shape functions evaluated at x.

    Parameters
    ----------
    x : float or array
        Spatial location x.
    XA1 : float
        Left element boundary.
    XA2 : float
        Right element boundary.

    Returns
    -------
    N1, N2, array
        The values of the shape functions N1(x) and N2(x).

    """

    # convert [XA1, XA2] to standard domain [-1, 1]
    if np.max(x) < 1.0:
        eps = (2.0 * x - XA1 - XA2) / (XA2 - XA1)
    else:
        eps = (2.0 * x - XA1 - XA2) / (XA2 - XA1)
        eps[-1] = -1

    # value shape function
    N1 = 0.5 * (1 - eps)
    N2 = 0.5 * (1 + eps)

    return N1, N2

def _g(x, y, e):
    warnings.filterwarnings("error")

    try:
        # one term asymptotic expansion
        # g = 1/x - np.exp(x**2 - y**2) * (1/y)
        # two-term aysmptotic expansion
        g = 1/x - 1/(2*x**3) - np.exp(x**2 - y**2)*(1/y - 1/(2*y**3))
        # three-term aysmptotic expansion (check this)
        # g = 1/x - 1/(2*x**3) + 3/(4*x**5) - np.exp(x**2 - y**2)*(1/y - 1/(2*y**3) + 3/(4*y**5))
    except RuntimeWarning:
        print(x, y)
        print('element', e)
        import sys; sys.exit()
    warnings.resetwarnings()

    return g.reshape([-1, 1])