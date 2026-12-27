# Dry primitive equations and their linearization in OpenLBM

> **Source and validation scope.** The following mathematical specification was checked against
> OpenLBM source at commit
> [9ee86543420d9871970b516cf6dc9de69ca64383](https://github.com/zsy1207/OpenLBM/tree/9ee86543420d9871970b516cf6dc9de69ca64383).
> It describes the intended equations and implemented discretization, not a
> claim of independently validated production physics. A small, commit-locked independent nonlinear
> finite-difference preflight has been performed; see the [preflight record](../validation/nonlinear_fd/reports/preflight-9ee.md).
> The [actual merged-revision dry-operator verification](../validation/nonlinear_fd/reports/results-ee528ad-provisional.md)
> passed all 97 cases and 602 directions on
> [ee528ad11335eaf19b0da456279433db85acbee1](https://github.com/zsy1207/OpenLBM/tree/ee528ad11335eaf19b0da456279433db85acbee1).
> The original run was explicitly authorized while actual main-push CI was
> pending. The [final acceptance record](../validation/nonlinear_fd/reports/acceptance-ee528ad.md)
> now confirms matching main CI 10/10 and lint 1/1, referencing the same
> immutable evidence without rerunning or changing the numerical checks.
> This does not establish old-LBM or published-case agreement, which remain
> distinct tasks. The equation-source links below identify the original
> audited formulation snapshot; the later independently reviewed I/O and
> formatter changes did not change that physical formulation.

OpenLBM is a **dry linear baroclinic model**, with hydrostatic primitive
equations in a terrain-following pressure coordinate. It computes linear
perturbations about a fixed atmospheric basic state. It is not a nonlinear
general circulation model: moist thermodynamics, interactive convection,
radiation, nonlinear perturbation–perturbation interactions and evolving
background fields are outside the strict production linear model. The separate,
explicitly opt-in [historical dry time integrator](legacy-tintgr-dry.md) can
include the historically retained quadratic dry kinetic-energy tendency; it
does not alter the linear operator or introduce moist physics.

The nonlinear equations below define the physical system being linearized.
They also provide the starting point for a separately implemented verification
oracle; OpenLBM's production operator does not evaluate that nonlinear model.

## 1. Coordinates, variables and units

Let longitude λ increase eastward, latitude φ increase northward, a be the
planetary radius, and Ω the rotation rate. Surface pressure is $p_s$, and

```math
\sigma=p/p_s,\qquad \pi=\ln(p_s/p_{\rm ref}),\qquad f=2\Omega\sin\varphi .
```

All horizontal derivatives in the equations are evaluated at **fixed σ**.
Let the eastward/northward wind be $\mathbf V=(u,v)$ and let T be the
absolute dry-air temperature. Define the horizontal gradient, divergence
and radial curl on the sphere:

```math
\nabla_\sigma q=\left(
  \frac{1}{a\cos\varphi}\partial_\lambda q,
  \frac{1}{a}\partial_\varphi q\right),
```

```math
D=\frac{\partial_\lambda u+\partial_\varphi(v\cos\varphi)}
        {a\cos\varphi},\qquad
\zeta=\frac{\partial_\lambda v-\partial_\varphi(u\cos\varphi)}
        {a\cos\varphi}.
```

Here ζ is **relative** vorticity. Absolute vorticity is $\eta=\zeta+f$.
Use $\Delta=\nabla_\sigma\cdot\nabla_\sigma$ for the spherical scalar
Laplacian. With streamfunction ψ and velocity potential χ:

```math
\Delta\psi=\zeta,\qquad \Delta\chi=D,\qquad
\mathbf V=\nabla_\sigma\chi+\hat{\mathbf k}\times\nabla_\sigma\psi,
```

```math
u=\partial_x\chi-\partial_y\psi,\qquad
v=\partial_y\chi+\partial_x\psi.
```

The physical state vector consists of (ζ,D,T,π). An overbar denotes a fixed
basic-state value and a prime denotes a perturbation, not a time derivative.
The absolute state in the underlying nonlinear equations is
$B=(\bar\zeta,\bar D,\bar T,\bar\pi)$; the production perturbation is x.

| Quantity | State units | Tendency / forcing units |
|---|---|---|
| $\zeta,D$ | s⁻¹ | s⁻² |
| $T$ | K | K s⁻¹ |
| $\pi=\ln(p_s/p_{\rm ref})$ | 1 | s⁻¹ |
| $p_s$ | Pa | Pa s⁻¹ |
| $u,v$ | m s⁻¹ | m s⁻² |
| geopotential $\Phi$ | m² s⁻² | — |
| $\dot\sigma$ | s⁻¹ | — |
| pressure velocity $\omega=Dp/Dt$ | Pa s⁻¹ | — |
| $\omega/p$ | s⁻¹ | — |

The current native default constants are:
$a=6371000\ {\rm m}$, $\Omega=7.292115\times10^{-5}\ {\rm s^{-1}}$,
$g=9.80665\ {\rm m\thinspace s^{-2}}$, $R_d=287.05\ {\rm J\thinspace kg^{-1}\thinspace K^{-1}}$,
$c_p=1004.64\ {\rm J\thinspace kg^{-1}\thinspace K^{-1}}$,
$p_{\rm ref}=100000\ {\rm Pa}$, and $\kappa=R_d/c_p$.
The sized C ABI permits explicitly configured constants. Do not assume the
defaults of a legacy executable are numerically identical.

For infinitesimal pressure perturbations,

```math
\pi'=\delta p_s/\bar p_s .
```

The native grid interface accepts Pa or Pa s⁻¹ and divides by the effective
basic-state surface pressure (locally varying $\bar p_s(\lambda,\varphi)$,
or the scalar resting-state value). If the interface declares log-pressure
units (`ps_is_pa=false`, C flag zero), the input is already π or its
tendency. Native grid pressure outputs are the **linear** diagnostic
$\delta p_s=\bar p_s\pi'$. For a finite perturbation of the exact logarithmic
variable the nonlinear pressure difference would instead be
$\bar p_s\thinspace\operatorname{expm1}(\pi')$; these are distinct diagnostics.

## 2. Continuity, vertical mass flux and hydrostatic balance

### 2.1 Continuous dry σ coordinate

Define

```math
A(\sigma)=\mathbf V(\sigma)\cdot\nabla_\sigma\pi,\quad
M(\sigma)=D(\sigma)+A(\sigma),\quad
S=\int_0^1 M(s)\,ds .
```

Integrating mass continuity in the column, with no mass flux across the
coordinate boundaries, gives

```math
\partial_t\pi=-S,\qquad
\dot\sigma(\sigma)=\sigma S-\int_0^\sigma M(s)\,ds,
\qquad \dot\sigma(0)=\dot\sigma(1)=0 .
```

Since $p=\sigma p_s$, along the flow,

```math
\frac{\omega}{p}=\partial_t\pi+A+\frac{\dot\sigma}{\sigma}
=A-\frac{1}{\sigma}\int_0^\sigma M(s)\,ds .
```

Hydrostatic balance in dry air is

```math
\partial_{\ln\sigma}\Phi=-R_d T ,
```

with fixed lower-boundary geopotential $\Phi_s$. Its perturbation is zero:
there is no independent prognostic lower-boundary geopotential in this model.

### 2.2 Layer mass and interface velocity

Let K be the number of layers. For formulas in this document use **canonical
top-to-bottom** order, with full levels $s_k$ for $k=0,\ldots,K-1$, interfaces
$h_k$ for $k=0,\ldots,K$, and layer thickness $d_k$:

```math
0=h_0<h_1<\dots<h_K=1,\quad
h_k<s_k<h_{k+1},\quad d_k=h_{k+1}-h_k>0,\quad\sum_k d_k=1.
```

The public API accepts either monotonic vertical order and returns data in
that same user order. Internally a mapping to canonical order makes the
above formulas orientation independent. Full and half levels, damping
profiles and every three-dimensional field must be consistently ordered.

```math
S=\sum_{k=0}^{K-1}d_k M_k,\qquad
\dot\sigma_i=h_i S-\sum_{q<i}d_q M_q,\qquad
\partial_t\pi=-S .
```

The two boundary interface velocities are exactly zero. A centered
mass-layer discretization of vertical transport of any full-level scalar or
eastward/northward velocity component X is

```math
\mathcal C_k(X;\dot\sigma)=
\frac{\dot\sigma_{k+1}(X_{k+1}-X_k)+
      \dot\sigma_k(X_k-X_{k-1})}{2d_k},
```

omitting the term with an absent neighbour at the top or bottom.
This is the positive $\dot\sigma\thinspace\partial_\sigma X$ contribution;
the tendency equations subtract it. A one-layer column has no internal
vertical advection.

### 2.3 Full-level hydrostatic and pressure-velocity discretization

For every interior layer $k\gt 0$, let

```math
\ell_k=\ln(h_{k+1}/h_k).
```

The **Simmons–Burridge** scheme uses

```math
\alpha_0=\ln 2,\qquad
\alpha_k=1-\frac{h_k}{d_k}\ell_k \quad(k>0),\qquad
\beta_k=\ell_k-\alpha_k .
```

The **legacy midpoint** scheme uses

```math
\alpha_k=\ln(h_{k+1}/s_k),\qquad
\beta_k=\ln(s_k/h_k)\quad(k>0).
```

In either case set the top-layer full-interval coefficient and $\beta_0$
to zero: no term $\ln(h_1/h_0)$ is evaluated. For legacy midpoint the top
$\alpha_0=\ln(h_1/s_0)$ is finite on ordinary valid levels. The schemes
may have distinct coefficients on the same full and half coordinates.
For Simmons–Burridge the interior α is independent of the exact position of
the full level inside a specified layer.

Using a fixed lower-boundary geopotential,

```math
\Phi_k-\Phi_s=R_d\left(\alpha_k T_k+
                    \sum_{q>k}\ell_q T_q\right)=(GT)_k.
```

In canonical order define

```math
G_{kq}=R_d
\begin{cases}
0,&q<k,\\
\alpha_k,&q=k,\\
\ell_q,&q>k .
\end{cases}
```

The discrete $\omega/p$ conversion uses the layer-mass adjoint W of
hydrostatic integration:

```math
W_{kq}=\frac{d_q G_{qk}}{R_d d_k}=
\begin{cases}
(d_q/d_k)\ell_k,&q<k,\\
\alpha_k,&q=k,\\
0,&q>k ,
\end{cases}
\qquad (\omega/p)_k=A_k-(WM)_k .
```

Consequently for arbitrary layer vectors D and T,

```math
\sum_k d_k D_k(GT)_k
=R_d\sum_k d_k T_k(WD)_k .
```

This is the discrete hydrostatic/adiabatic adjoint relation; it is not a
claim that the complete forced, damped, truncated time integrator conserves
nonlinear energy exactly.

### 2.4 Optional Arakawa–Suarez vertical physics

`VerticalScheme.ARAKAWA_SUAREZ` (C ABI V2 code `2`) provides an opt-in
Exner-coordinate sigma discretization for comparisons to historical LBM
configurations. It does not replace the Simmons–Burridge default or the
v0.1 midpoint option. Use the recorded full and half sigma arrays and
physical constants when reproducing an experiment.

For the same canonical geometry, set

```math
a_k=\left(\frac{h_{k+1}}{s_k}\right)^\kappa-1,
\qquad b_k=1-\left(\frac{h_k}{s_k}\right)^\kappa,
\qquad \alpha_k=\frac{a_k}{\kappa},\quad \beta_k=\frac{b_k}{\kappa}.
```

The hydrostatic matrix above is defined with the normalized full interval
$\ell_k=\alpha_k+\beta_k$ rather than a logarithmic interval. At the top
there is no hydrostatic row above the layer, and $h_0 b_0=0$. This makes
storage of the top-layer $\beta_0$ unnecessary. The mass adjoint W remains
valid. Define the pressure-gradient/adiabatic coefficient

```math
\widehat\kappa_k=\frac{h_{k+1}a_k+h_k b_k}{d_k},
\qquad \lambda_k=\widehat\kappa_k/\kappa .
```

The momentum pressure-gradient factor becomes $R_d\lambda_k T_k$ and
compression in the thermodynamic equation becomes
$\kappa T_k[\lambda_k A_k-(WM)_k]$. In particular, W must **not** be
multiplied by another $\lambda_k$. On a grid whose full-level Exner values
are the layer means of $\sigma^\kappa$, $\widehat\kappa_k=\kappa$; on an
arbitrary valid grid it need not be equal.

At an internal face $i$ between upper level $u=i-1$ and lower level $l=i$,
let

```math
w_u=\frac{a_u}{1-(s_u/s_l)^\kappa},\qquad
w_l=\frac{b_l}{(s_l/s_u)^\kappa-1},\qquad
T_i^*=w_u T_u+w_l T_l .
```

These are the AS temperature weights, **not** normalized averaging weights.
The compatibility option uses $w_u=w_l=1/2$ at the top internal face
($i=1$), a historical boundary convention. The temperature transport is

```math
\frac{\dot\sigma_{k+1}(T_{k+1}^*-T_k)
 +\dot\sigma_k(T_k-T_k^*)}{d_k},
```

omitting both closed-boundary terms. It enters the temperature tendency
with a minus sign. Momentum uses the existing centered face transport.
For a single layer there are no internal faces. The hydrostatic/adiabatic
adjoint and all pressure and temperature coefficients are applied consistently
in the resting and general physical operators and the gravity-wave split.
This is a strictly **linear dry** model about the supplied base: a historical
model may additionally use different time integration, vertical diffusion,
humidity/virtual-temperature feedback, and finite-amplitude terms.
Selecting AS alone does not assert equivalence to that model. See
[Arakawa and Suarez (1983)](https://doi.org/10.1175/1520-0493%281983%29111%3C0034%3AVDOTPE%3E2.0.CO%3B2)
and the [public DCPAM sigma-coordinate equations (3.57–3.77)](https://www.gfd-dennou.org/library/dcpam/dcpam5/dcpam5-20090405/doc/basic_equations/htm/node3.htm).

### 2.5 Equivalent normalized scan and grid validity

The production operator uses an algebraically equivalent O(K) vertical scan
instead of applying a dense W at every grid point. Define $a_k$, the
mass-weighted mean M above the upper interface, by

```math
a_0=0,\qquad
a_{k+1}=\frac{h_k}{h_{k+1}}a_k+
         \frac{d_k}{h_{k+1}}M_k .
```

Then the normalized internal interface velocity and the adiabatic term are

```math
\dot\sigma_i/h_i=S-a_i\quad(0<i<K),\qquad
(WM)_k=\alpha_k M_k+\ell_k\frac{h_k}{d_k}a_k .
```

At top use no $\ell_0 h_0/d_0$ term. For vertical transport compute
$\dot\sigma_i/d_k=(h_i/d_k)(S-a_i)$ directly, omitting boundary faces.
For hydrostatic integration use a running sum from the surface upward.
These ratio-first formulas avoid some avoidable underflow from computing
a very small absolute mass flux and subsequently dividing by a thin layer.

The mathematical domain of the discretization requires **strictly positive,
representable** layer thicknesses and finite coefficients. For ordinary
atmospheric profiles explicit full and half levels should be verified
before using any comparison. The current source checks supplied half-level
brackets; in extreme machine-adjacent inputs even arithmetic midpoint
generation may become unrepresentable, and the legacy direct logarithmic
ratios can overflow for extraordinarily small positive levels. Do not
infer validation of these unusual input boundaries from the physical
equations or the independent low-degree scientific tests.

Fresh Python/V2 models default to Simmons–Burridge. For the recognized default
CCSR/NIES L20 full profile (in top-to-bottom order),

```text
0.00829901 0.0248800 0.0349146 0.0449337 0.0598005
0.0846830  0.12440   0.17457   0.22953   0.29450
0.36948    0.45447   0.54946   0.64954   0.74468
0.82977    0.89988   0.94995   0.97999   0.99500
```

the default SB/AS half interfaces are

```text
0.00 0.02 0.03 0.04 0.05 0.07 0.10 0.15 0.20 0.26 0.33
0.41 0.50 0.60 0.70 0.79 0.87 0.93 0.97 0.99 1.00
```

Other automatic grids use midpoint interfaces, unless explicit half levels
are supplied. Native default storage is surface-to-top; read back the actual
coordinates, do not reverse only one of the arrays. The original v0.1
C configuration preserves legacy midpoint interpretation. NetCDF/xarray
can preserve explicit half levels and scheme when produced by the model;
GRIB full-level coordinates alone do not encode this information.

## 3. Nonlinear dry equations from which L is derived

Let $T_{\ast}(k)$ be any fixed horizontally uniform reference temperature
profile. In the implemented split it is the area-weighted effective
basic temperature $\langle\bar T_k\rangle$, fixed for both basic
and perturbed evaluations. Let

```math
\theta_k=T_k-T_{*,k},\quad E_k=\tfrac12 |\mathbf V_k|^2,
\quad \eta_k=\zeta_k+2\Omega\sin\varphi .
```

At each layer introduce the momentum tendency flux-vector and scalar:

```math
\mathbf Q_k=(\eta_k v_k,-\eta_k u_k)
             -\mathcal C_k(\mathbf V;\dot\sigma)
             -R_d\theta_k\nabla_\sigma\pi ,
\qquad
H_k=\Phi_k+E_k+R_d T_{*,k}\pi .
```

The inviscid, dry physical tendencies are

```math
\begin{aligned}
\partial_t\zeta_k &= (\nabla_\sigma\times\mathbf Q_k)\cdot\hat{\mathbf k},\\
\partial_t D_k &= \nabla_\sigma\cdot\mathbf Q_k-\Delta H_k,\\
\partial_t T_k &= -\nabla_\sigma\cdot(\mathbf V_k\theta_k)
 +\theta_k D_k-\mathcal C_k(T;\dot\sigma)
 +\kappa T_k(\omega/p)_k,\\
\partial_t\pi &= -S .
\end{aligned}
```

The pressure split is an identity
$-R_d T\nabla_\sigma\pi=-R_d\theta\nabla_\sigma\pi-\nabla_\sigma(R_d T_{\ast}\pi)$;
the thermal flux split is the advective identity
$-\mathbf V\cdot\nabla_\sigma T=-\nabla_\sigma\cdot(\mathbf V\theta)+\theta D$
because $T_{\ast}$ is horizontally constant. These identities also organize the
discrete spectral implementation. Products are transformed/projected at the
stated finite spectral truncation; a discrete product rule is not assumed
after arbitrary spectral projection.

For the nonlinear verification reference, linear Rayleigh and Newtonian
terms may be applied relative to any **fixed** target, and additive forcing
can be omitted, because both choices have the same derivative as the
production system. The reference is not a nonlinear climate model.

## 4. Tangent-linear operator about a fixed basic state

Choose a prescribed basic state $B$. It need not be a steady solution of
the inviscid nonlinear equations: the background is held fixed and the
linear perturbation equation does not integrate the basic-state tendency
$F(B)$. Define $L=F'(B)$ on the physical spectral state subspace.

First differentiate the pressure-advection and mass diagnostics:

```math
\begin{aligned}
A'_k&=\bar{\mathbf V}_k\cdot\nabla_\sigma\pi'
    +\mathbf V'_k\cdot\nabla_\sigma\bar\pi,\\
M'_k&=D'_k+A'_k,\qquad S'=\sum_k d_k M'_k,\\
\dot\sigma'_i&=h_i S'-\sum_{q<i}d_q M'_q,\qquad
(\omega/p)'_k=A'_k-(WM')_k,\\
\Phi'_k&=(GT')_k .
\end{aligned}
```

In the following, $\mathcal C$ is bilinear in X and the given interface
velocity. Thus

```math
\delta\mathcal C_k(X)=\mathcal C_k(\bar X;\dot\sigma')
                       +\mathcal C_k(X';\bar{\dot\sigma}).
```

Let $\bar\eta_k=\bar\zeta_k+f$ and
$\bar\theta_k=\bar T_k-T_{\ast,k}$. The linear momentum vector and scalar are

```math
\begin{aligned}
\mathbf Q'_k={}&(\bar\eta_k v'_k+\zeta'_k\bar v_k,
                  -\bar\eta_k u'_k-\zeta'_k\bar u_k)\\
&-\delta\mathcal C_k(\mathbf V)\\
&-R_d(T'_k\nabla_\sigma\bar\pi+\bar\theta_k\nabla_\sigma\pi'),\\
H'_k={}&(GT')_k+\bar u_k u'_k+\bar v_k v'_k+R_dT_{*,k}\pi'.
\end{aligned}
```

The complete dry perturbation tendencies, before explicit linear damping and
forcing, are

```math
\begin{aligned}
L_\zeta(x)_k&=(\nabla_\sigma\times\mathbf Q'_k)\cdot\hat{\mathbf k},\\
L_D(x)_k&=\nabla_\sigma\cdot\mathbf Q'_k-\Delta H'_k,\\
L_T(x)_k&=-\nabla_\sigma\cdot(\bar{\mathbf V}_k T'_k
                              +\mathbf V'_k\bar\theta_k)
              +T'_k\bar D_k+\bar\theta_k D'_k
              -\delta\mathcal C_k(T)\\
&\quad+\kappa\left[\bar T_k(\omega/p)'_k
                    +T'_k\overline{(\omega/p)}_k\right],\\
L_\pi(x)&=-S' .
\end{aligned}
```

Coriolis appears through the absolute-vorticity term—there is no additional
separate Coriolis term to add to these equations. Hydrostatic integration
acts on **temperature perturbations**. Include both factors of each
linearized nonlinear product; in particular the background sigma velocity
and $\overline{\omega/p}$ terms do not in general vanish for a 3D basic
state.

A resting basic state has no wind, zero horizontal $\nabla\bar\pi$,
no background $\dot\sigma$ or $\omega/p$, and horizontally constant
temperature on each layer. Its vertical temperature stratification, gravity
waves and Coriolis remain active. The native resting-state route uses
equivalent spectral equations without grid transforms. Do not equate a
general windless raw grid with the special resting route unless all its
effective fields agree.

### Effective basic states

The model computes diagnostics from the effective committed basic state.
A direct raw setter retains the grid wind and temperature; vorticity,
divergence and horizontal pressure gradients are computed spectrally at the
configured truncation. A raw non-band-limited basic state therefore need not
be exactly the same discrete system as a fully band-limited nonlinear model.
Opt-in `spectral_truncate=True` projects the wind, temperature and
log-pressure consistently and reconstructs pressure from the projected
logarithm. For source-to-source scientific comparisons archive both input
and effective readback, and quantify the difference.

For ordinary atmospheric pressure, $\bar\pi=\ln\bar p_s-\ln p_{\rm ref}$.
The historical raw-grid path currently clamps input pressure below 1 Pa
before forming its base log-pressure, whereas the opt-in projected path
does not perform that clamp. Do not use such non-atmospheric edge inputs
as though their basic states were identical.

## 5. Explicit linear damping and horizontal diffusion

Subtract $r_\zeta(k)\zeta_k'$, $r_D(k)D_k'$, $r_T(k)T_k'$ from the first
three tendencies, and $r_\pi\pi'$ from the pressure tendency. The optional
`pi_damping` rate applies to **all** pressure modes (including the spatial
mean), default zero. It changes the physical equations and must be recorded
separately from an auxiliary steady pin.

The default Rayleigh/Newtonian damping comprises baseline and smooth top/
bottom ramps. With $d_{\rm day}=86400\thinspace{\rm s}$,

```math
b(\sigma)=\left[\max(0,(\sigma-0.70)/0.30)\right]^2,\qquad
s(\sigma)=\left[\max(0,(0.06-\sigma)/0.06)\right]^2 ,
```

```math
r_\zeta=r_D=(20d_{\rm day})^{-1}
 +b/d_{\rm day}+s/(2d_{\rm day}),\qquad
r_T=(15d_{\rm day})^{-1}+b/d_{\rm day}+s/(2d_{\rm day}).
```

Explicit rates in s⁻¹ override these defaults. A named experimental weak
free-tropospheric preset has its own profile; it does not by itself certify
equivalence to a published legacy experiment.

For truncation N (often denoted T in such labels as T42L20), total
wavenumber n, integer hyper-diffusion power q, and truncation-scale
e-folding time $\tau_h\gt 0$, the scalar temperature rate is

```math
r_h^T(n)=\tau_h^{-1}
   \left[\frac{n(n+1)}{N(N+1)}\right]^q .
```

The same rate applies to vorticity/divergence in legacy momentum mode.
The default shifted momentum mode instead preserves solid-body rotation:

```math
r_h^{\rm mom}(n)=
\begin{cases}
0,&n=0,1,\\
\tau_h^{-1}\dfrac{[n(n+1)]^q-2^q}{[N(N+1)]^q-2^q},
    &n\ge2,\ N\ge2.
\end{cases}
```

The opt-in `HdiffMomentumMode.HISTORICAL_SHIFTED` instead keeps the scalar
normalization while subtracting the same solid-body numerator:

```math
r_h^{\rm hist}(n)=
\begin{cases}
0,&n=0,1,\\
\tau_h^{-1}\dfrac{[n(n+1)]^q-2^q}{[N(N+1)]^q},&n\ge2,\ N\ge2.
\end{cases}
```

It preserves the same solid-body null but its rate at N is
$\tau_h^{-1}(1-[2/(N(N+1))]^q)$, not exactly $\tau_h^{-1}$.
This linear dry option matches the normalization of the historical
discretization; it does not alone specify a historical time-stepping algorithm.
For N=1 both shifted momentum conventions are identically zero. These rates
multiply the corresponding spectral coefficients with a **minus** sign.
Temperature diffusion is unshifted; pressure is not hyper-diffused.
The default $q=2$ is biharmonic ($\nabla^4$), with $\tau_h=86400\thinspace{\rm s}$.
Nonpositive $\tau_h$ or q<1 disables the rate in current implementation.
Use explicit units: an order-four legacy diffusion operator corresponds
to q=2 here, and input e-folding times are seconds, not days.

## 6. Horizontal spectral discretization and admissible modes

OpenLBM uses triangular spherical harmonic truncation
$0\le m\le n\le N$, with $M=(N+1)^2$ real coefficients per scalar field.
Set $\mu=\sin\varphi$. The sphere-normalized associated Legendre functions
satisfy $P_0^0=1$ and use the positive diagonal $P_m^m$ (no
Condon–Shortley phase). For m>0 the contribution of $c_{mn}=c^R+i c^I$
to a real scalar field is

```math
2P_n^m(\mu)\left[c^R_{mn}\cos(m\lambda)
                      -c^I_{mn}\sin(m\lambda)\right].
```

For m=0 only real coefficients occur. The Laplacian eigenvalue is
$-n(n+1)/a^2$; inverse for nonzero n is $-a^2/[n(n+1)]$, with zero
inverse for n=0. The Gaussian latitude nodes are south-to-north and the
longitudes begin at zero and increase eastward, with wrap at 360°.
Latitude quadrature weights sum to 2; for $N_\lambda$ longitudes the
normalized global area mean is

```math
\langle q\rangle=
\frac{1}{2N_\lambda}\sum_{j,i}w_jq(\mu_j,\lambda_i).
```

The coefficient Parseval weight for an area-normalized squared norm is 1
for m=0 and 2 for each real/imaginary component of m>0. Physical mass-
weighted layer diagnostics additionally need $d_k\bar p_s/g$ at each
grid cell. Gaussian area × layer thickness alone is a useful σ-volume
weight, not the full variable column mass weight.

Native real packing is m-major: the m=0 values n=0…N first; then
m=1…N, each n=m…N with consecutive real and imaginary components.
For m>0 the first index at order m is

```math
j_m=(N+1)+2\sum_{r=1}^{m-1}(N-r+1),
```

and the real index for degree n is $j_m+2(n-m)$, followed by its
imaginary index. The flat perturbation contains $(3K+1)M$ doubles:
all K ζ layers, all K D layers, all K T layers, then one π field. Within
each layer coefficients follow the above ordering. Grid data are
[K,latitude,longitude] in row-major order, pressure is [latitude,longitude].
No additional packing transform of π is needed when the coefficients
already represent dimensionless log-pressure.

The native minimum sampling is an even latitude count at least N+1 and
a 5-smooth longitude count ($N_\lambda = 2^a 3^b 5^c \ge 4$) at least
2N+2 (older `v0.1`/`v0.2.0` native libraries require a power-of-two
longitude count). A quadratic-product grid has $2N_\varphi\ge 3N+1$ and
$N_\lambda\ge 3N+1$; on `main` (post-`0.2.0`), the default
`GridSizingMode.SMOOTH` chooses the smallest even
$N_\varphi\ge\lceil(3N+1)/2\rceil$ and smallest even 5-smooth
$N_\lambda\ge\max(3N+1,\,2N_\varphi)$ (minimum 8, ensuring
$N_\lambda\ge 2N_\varphi$ so zonal equatorial spacing does not exceed
meridional spacing; e.g., T31 `48x96`, T63 `96x192`, while T21 `32x64`,
T42 `64x128`, and T85 `128x256` are unchanged; pass
`grid_sizing="legacy_pow2"` for `v0.1`/`v0.2.0` power-of-two defaults
such as T31 `64x128` or T63 `128x256`), and the Python API warns for a
smaller aliased grid.
For independent nonlinear cubic-product finite differences use a common
oversampled grid initially satisfying $2N_\varphi\ge4N+1$ and
$N_\lambda\ge4N+1$, then check doubling it. Products involving
metric factors or exact pressure exponential do not generally become
band-limited merely by meeting these bounds.

### 6.1 Global-mean vorticity/divergence

The global area integrals of a smooth tangent vector's curl and divergence
vanish on a closed sphere:

```math
\int_{\mathbb S^2}\zeta\,dA=0,\qquad
\int_{\mathbb S^2}D\,dA=0.
```

Hence the ζ and D n=m=0 coefficient on every level is not a physical
wind degree of freedom. The scalar grid packing interface
`openlbm_state_grid_to_spec` now explicitly zeros these two groups of
mean coefficients (change in #89). Grid-based steady and transient
forcing interfaces, including the CLI, undergo this projection;
Python warns on significant removed forcing means. Temperature and pressure
means are **not removed**.

Direct spectral entry points continue to use the caller's coefficients
without projection: callers must supply zero ζ/D mean to represent
physical wind or wind tendencies. The native low-level operator maintains
an artificial stabilizing diagonal on the nonphysical n=0 ζ/D entries;
nonphysical mean divergence passed directly can leak into mass and heating.
Do not use that auxiliary extension as an atmospheric equation or compare
it in the independent physical finite-difference test.

When reproducing an older calculation, distinguish raw input fields from
the actually applied spectral forcing: archive original and projected
forcing, layerwise area means/scale and projection rules. A historical
single-signed vortex or divergence source must not be described as the
same effective forcing until its mean treatment in the old executable
has been established.

### 6.2 Log-pressure mean and mass conservation

Absent explicit pressure damping, a spatially constant additive
$\pi'$ has no horizontal gradient and is a right-null physical gauge
direction. This does not imply that every physical tendency has zero
mean log-pressure. In a non-resting background the circulation and pressure
gradient interactions may generate a mean $\partial_t\pi'$.

Continuously, with smooth closed-sphere fields, no pressure damping and
no external mass source,

```math
\langle p_s\,F_\pi(B)\rangle=0,
```

equivalently the integral of $p_s/g$ is conserved. The linearized identity
about a **nonsteady** B is

```math
\left\langle\bar p_s\left[L_\pi(x)+\pi' F_\pi(B)\right]\right\rangle=0 .
```

Do not omit the second term unless the relevant basic-state pressure
tendency vanishes. This continuous identity must be distinguished from
a projected discrete equation. Exact $p_s=p_{\rm ref}e^\pi$ is not a
band-limited function of a band-limited π; truncating a log-pressure
tendency may leave a nonzero projected mass diagnostic. The independent
validation reports unprojected and projected diagnostics, with damping
and quadrature masks, rather than assuming every projected tendency
has exactly zero mass integral.

## 7. Forced perturbation problem, residuals and time stepping

With specified additive forcing f,

```math
\dot x=Lx+f,\qquad\hbox{steady: }Lx+f=0\quad (Lx=-f).
```

Grid forcing data are SI tendencies; do not substitute a state variable or
an accumulated temperature change into a tendency field. A fixed additive
forcing has zero derivative with respect to x. State-dependent pressure
conversion or nonlinear heating would require a different linearization.

The public native `apply_operator` returns **physical** L (plus the stated
auxiliary diagonal on inadmissible mean ζ/D). It does not apply a steady
pressure pin. The undamped or practically undamped π mean makes steady
Krylov inversion singular: when $r_\pi\le10^{-12}\ {\rm s^{-1}}$, the
current steady path adds an auxiliary decay $10^{-6}\ {\rm s^{-1}}$
on the uniform π coefficient, i.e.

```math
L_{\rm pinned}x=Lx-r_{\rm pin}e_{\pi0}x_{\pi0}.
```

This modifies the auxiliary algebraic solve, not physical L. It is a weak
diagonal, not an assertion that the actual physical pressure mean is
identically zero. A small residual of $L_{\rm pinned}x+f$ can coexist
with a large physical residual $Lx+f$, for instance a forcing incompatible
with the undamped mean equation. Report physical and pinned residuals
separately. If physical convergence is required, a merely pinned-converged
solution must not be reported as a physically converged steady response.

Native solvers are matrix-free GMRES (flexible for the non-resting
single-precision preconditioner) and BiCGSTAB. They use a preconditioner to
accelerate inversion; its approximations do not define L. The chosen
convergence norm is either raw Euclidean coefficient indexing or the
energy-scaled weighting. The latter uses, for each m/n coefficient,
$s_m=1$ if m=0 else $\sqrt2$,
$T_r(k)=\max(T_{\ast}(k),100\ {\rm K})$,
$d_r(k)=\max(d_k,10^{-6})$, and
$c_r=\sqrt{R_d T_r(k_{\rm surface})}$:

```math
w_{\zeta,D}=s_m\sqrt{d_r(k)}\,\frac{a}{\sqrt{n(n+1)}}
\quad(n>0),\quad
w_T=s_m\sqrt{d_r(k)}\sqrt{\frac{c_p}{T_r(k)}},\quad
w_\pi=s_m c_r .
```

The auxiliary n=0 momentum weight uses a instead of $a/\sqrt{n(n+1)}$.
Thus the scaled tendency components have comparable acceleration units;
the **relative** residual $\lVert W_L(Lx+f)\rVert_2/\lVert W_L f\rVert_2$ is dimensionless.
Use only the physical residual in the selected norm for the public
`converged` flag. When f=0 the zero-forcing path is treated separately.
Never equate a small residual norm with guaranteed pointwise solution
accuracy on an ill-conditioned system. The energy scale, including its
small-level and temperature floors, is not identical to the independent
physical per-field Gaussian RMS used for scientific comparisons.
Python defaults to energy-scaled convergence; legacy C entry points without
a norm selector preserve the unscaled contract.

The time integrator uses the physical L, with no steady pressure pin.
One available explicit scheme is RK4. The semi-implicit method splits
$L=L_0+L_e$, where $L_0$ contains the horizontally homogeneous gravity
wave couplings and a reference linear damping, and $L_e$ is the
remainder. With $a_h=\Delta t/2$ and $A_h=I-a_hL_0$, the implemented
predictor/corrector is

```math
A_h x^*=x+\Delta t(Lx+f)-a_hL_0x,
```

```math
A_h x_{\rm next}=x+a_h(Lx+Lx^*)+\Delta t f-a_hL_0x^* .
```

This is an IMEX Crank–Nicolson/explicit predictor-corrector construction,
not the old LBM leapfrog/Asselin time method. The implicit solve is based
on a hydrostatic gravity-wave reference system. Artificial reference
diagonal floors used for some mean-mode L0/preconditioner pivots are not
extra physical damping—the explicit remainder uses the full physical L.
The physical mean temperature tendency is governed by its configured
Newtonian damping and coupling. Semi-implicit treatment of the gravity
waves does not confer unconditional stability on the explicit Coriolis,
advection or all other components. Check actual time-step refinement.
A finite integration completion and a finite trailing physical tendency
residual do not imply a stable or a steady response.

## 8. Distinguish vertical compatibility from old-model equivalence

The legacy midpoint option is an OpenLBM vertical scheme; do not equate it
automatically with every historical LBM's AS vertical differences.
For an apples-to-apples comparison first pin the exact old executable,
configuration, physical constants, full and half σ grid, old input and
effective spectral forcing, and reference history. Align coordinates and
units before using the same Gaussian area weights. Do not interpolate
unnecessarily, replace a basic state or use a different pressure
diagnostic without reporting that difference.

In the historical heating-only ln_solver2.2 cases used for
comparison (specific legacy metadata must be independently checked):

- AS vertical physics is now available separately through the opt-in AS
  scheme. Historical implicit vertical diffusion and two-level time-filtered
  stepping/startup differ from modern SB/IMEX. A long diffusion coefficient
  timescale need not imply a small discrete rate on thin sigma layers.
- A heating-only classic run is not necessarily an exactly dry linear model:
  the old program can contain water-related terms or finite-amplitude
  kinetic-energy terms. Require genuine zero-Q evidence for the dry comparison.
  The strict dry AS linear option has no humidity state or quadratic KE;
  `LegacyTintgrDry(historic_ke=True)` opts into the historical dry KE term
  separately without changing the strict linear operator.
- Historical shifted momentum diffusion may use a different denominator
  normalization. With a common scalar e-folding, new shifted momentum
  diffusion removes the degree-one contribution and **renormalizes** to
  the specified rate at N; an old shifted numerator with unshifted
  denominator is not mathematically identical. The explicit opt-in
  `historical_shifted` momentum mode implements the latter convention;
  the modern `shifted` default is unchanged.
- Forcing must use actual dln(ps)/dt, not a Pa/s field with an assumed
  globally uniform base pressure. Confirm old spectral treatment of the
  mean vorticity/divergence forcing.
- If the old archived pressure perturbation was output as
  $\bar p_s\operatorname{expm1}(\pi')$ for each history sample,
  transform **each corresponding new sample** before taking its daily
  mean. This is not the same as exponentiating daily mean π; retain
  separate native linear pressure outputs.
- Respect the old observation clock, time averaging weights and startup
  convention (the historical zero-weight first sample can shorten the
  first day's accumulation). Record a clock-matched and, when useful,
  zero-start or refined-time-step sensitivity independently.
- Old humidity/liquid-water fields are retained only as exact-zero Q/QL
  audit evidence under the [dry reference contract](../examples/legacy_comparison/dry-reference-contract.md),
  never as an OpenLBM response field. Compare dry streamfunction, velocity
  potential, pressure velocity or geopotential diagnostics only when their
  definitions and sampling are equivalent. Dry equations do not silently
  substitute a different old diagnostic.

Thus the first old-vs-new experiments are **same-input closest-physics
transient comparisons**, with exactly recorded remaining differences,
not a proof of matched equations. Quantitative pattern correlations,
weighted bias/RMSE/relative errors and units belong in a separate validated
results report. Published-case reproduction similarly requires explicit
forcing/basic-state definitions and data availability, distinguishing
reconstruction from exact reproducibility.

## 9. Independent validation status and acceptance plan

The following is the original acceptance protocol for the frozen 9ee
formulation. The independently executed ee528ad report linked above passed
97 cases / 602 directions for the explicitly covered Simmons–Burridge and
legacy-midpoint schemes with default SI constants. It is not an acceptance
report for all current options or different physical constants. Later
independent synthetic tests cover [opt-in AS](../tests/test_arakawa_suarez.py)
and the [combined AS + `historical_shifted` mode](../tests/test_historical_hdiff.py),
as described in the [FD verification scope](../validation/nonlinear_fd/README.md). Those
test the dry linear operator at default constants, not the full finite-
amplitude historical dry time method or genuine old-model agreement.

1. Pin Git commit/tree, build record and shared-library SHA; confirm public
   physical constants and mode/axis conventions, including analytic scalar
   and vector harmonics. The independent NumPy oracle constructs the
   associated Legendre basis and Gaussian quadrature itself. It must not
   call the production SHT, G/W or derivatives to calculate F. A production
   transform may be compared only as a separate boundary identity, with
   its output excluded from the oracle.
2. Use the same effective band-limited B, fixed $T_{\ast}$, explicit unequal
   half levels, both storage orders and vertical schemes. Test rest,
   stratified rest, zonal and genuinely divergent/asymmetric 3D basic
   states, plus a representable raw case. Test individual ζ,D,T,π
   perturbations, isolated signed real/imaginary modes, mixed seeded
   directions and uniform π gauge. Explicitly distinguish no damping,
   positive physical π damping and shifted/legacy momentum diffusion.
3. For a physical perturbation h, evaluate **independently**

   $$D_\epsilon F(B)[h]=\frac{F(B+\epsilon h)-F(B-\epsilon h)}{2\epsilon}$$

   and compare against one native physical $Lh$. Sweep a range of
   ε with realistic state scales (approximately 1 m/s wind, 1 K temperature,
   $10^{-3}$ log-pressure). Also record the forward remainder
   $F(B+\epsilon h)-F(B)-\epsilon Lh$. At fixed resolved grid, genuine
   cubic centered terms should show order-two error before roundoff;
   quadratic/linear terms may already be roundoff-limited. Do not require
   a slope from an analytically zero cubic term.
4. Report per-variable Gaussian area×actual layer-thickness RMS and grid
   maximum absolute error, π area only, with SI units. Use explicit
   absolute thresholds for near-zero quantities and relative thresholds
   only for active reference magnitude. Check convergence over multiple
   adjacent ε values and rounding limits; do not select a single favorable
   ε or adjust failed thresholds silently. Keep term-level diagnostics and
   the raw/projected pressure mass identities distinct. Oversample and
   double the grid to quantify quadrature/truncation effects.
5. Keep the solver outside the FD oracle, and independently check
   steady physical versus pinned residuals and the stability/time-step
   convergence of integration in separate tasks.

The preparatory purely synthetic standalone mathematical tests (basis,
signs, Parseval, vertical adjoint, mass and boundary identities) and
synthetic adapter/entry-gate tests were performed separately. They do
**not** substitute for actually comparing the independent nonlinear
derivative to the production L, nor for a published case reproduced using
verified input data.

## References and source concordance

The physical formulation and layer-adjoint approach are independently
formulated using these primary scientific references:

- Watanabe, M. and Kimoto, M. (2000), *Atmosphere–ocean thermal coupling in
  the North Atlantic: A positive feedback*, Appendix B,
  [DOI](https://doi.org/10.1002/qj.49712657017),
  [public copy, Appendix B](https://www.aoml.noaa.gov/ftp/pub/phod/sklee/public/hyunsoo/watanabe_kimoto_2000_qjrms.pdf#page=23).
- Simmons, A. J. and Burridge, D. M. (1981), *An energy and
  angular-momentum conserving vertical finite-difference scheme and hybrid
  vertical coordinates*,
  [DOI](https://doi.org/10.1175/1520-0493(1981)109%3C0758:AEAAMC%3E2.0.CO;2).
- ECMWF IFS documentation, Cy36r1, Part III, Chapter 2,
  [Dynamics and numerical procedures](https://www.ecmwf.int/sites/default/files/elibrary/2010/9232-part-iii-dynamics-and-numerical-procedures.pdf#page=7).
  The pure-sigma hydrostatic dry specialization is used here; OpenLBM is
  not the full IFS hybrid-coordinate model.

Reviewed OpenLBM implementation snapshot (all links to the source commit
specified at the top of this draft):

- [Grid and state dimensions / canonical level ordering](https://github.com/zsy1207/OpenLBM/blob/9ee86543420d9871970b516cf6dc9de69ca64383/cpp/include/openlbm/grid.hpp)
  and [σ defaults, α/β coefficients, hydrostatic/adiabatic matrices and damping](https://github.com/zsy1207/OpenLBM/blob/9ee86543420d9871970b516cf6dc9de69ca64383/cpp/src/grid.cpp).
- [Harmonics and transform conventions](https://github.com/zsy1207/OpenLBM/blob/9ee86543420d9871970b516cf6dc9de69ca64383/cpp/src/spectral.cpp).
- [Physical/resting/general operator, normalized column scan, hyperdiffusion and IMEX reference](https://github.com/zsy1207/OpenLBM/blob/9ee86543420d9871970b516cf6dc9de69ca64383/cpp/src/operator.cpp).
- [Physical versus pinned residuals, equation scale and integration](https://github.com/zsy1207/OpenLBM/blob/9ee86543420d9871970b516cf6dc9de69ca64383/cpp/src/solver.cpp).
- [Native C ABI](https://github.com/zsy1207/OpenLBM/blob/9ee86543420d9871970b516cf6dc9de69ca64383/cpp/include/openlbm/c_api.hpp)
  and [basic-state diagnostics, pressure conversion and grid mean-forcing projection](https://github.com/zsy1207/OpenLBM/blob/9ee86543420d9871970b516cf6dc9de69ca64383/cpp/src/c_api.cpp).
- [Python field, scheme, units and forcing entry points](https://github.com/zsy1207/OpenLBM/blob/9ee86543420d9871970b516cf6dc9de69ca64383/python/openlbm/model.py)
  and [#89 global-mean and GRIB input correction](https://github.com/zsy1207/OpenLBM/pull/89).

Implementation-specific conventions are documented for the stated revision;
consult the final source and independently validated results before claiming
reproduction or scientific agreement.
