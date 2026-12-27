# Lorenz-63: numerical integration and visualisation

The Lorenz equations describe a three-dimensional deterministic dynamical system,

$$\dot x=\sigma(y-x),\qquad \dot y=x(\rho-z)-y,\qquad \dot z=xy-\beta z.$$

The usual parameters here are $\sigma=10$, $\rho=28$ and $\beta=8/3$.
The trajectory is determined by its initial state, although nearby states may diverge rapidly. A visually plausible attractor does not establish accuracy of the particular trajectory.

## Numerical methods

Let $u=(x,y,z)^T$ and $\dot u=f(u,t)$. With $h=T/N$, RK4 evaluates four slope estimates at the start, midpoint (twice) and end of a step. Their weighted sum is

$$u_{k+1}=u_k+\frac{h}{6}(k_1+2k_2+2k_3+k_4).$$

The alternative uses three RK4 startup steps followed by the four-step Adams–Bashforth predictor and Adams–Moulton corrector. The corrected state uses derivatives of the complete predicted vector. Earlier code traversed timesteps backwards, mixed derivative components, and ignored the requested final time. The revised methods advance forwards on the same grid.

![Numerical convergence comparison](integrator_comparison.svg)

The plot compares endpoint errors at $T=1$, using SciPy DOP853 with tight tolerances as a *numerical* reference. It illustrates finite-time error; the curve cannot establish long-time agreement or prove a global error bound. RK4 remains the simple fixed-step default, with adaptive DOP853 useful when an accurate finite-time reference is needed.

## Running

```sh
python -m pip install numpy scipy matplotlib pygame
python LorenzAttractor.py
python compare_integrators.py
python -m unittest test_integrators.py
```

The graphical application uses Pygame. The numerical tests and comparison are headless.
[Reference: SciPy integration methods](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html).

On the five tested grids, RK4 had a smaller endpoint error than AB4–AM4; at $h=0.005$ the errors were approximately $2.53\times10^{-6}$ and $1.68\times10^{-4}$ respectively. This comparison supports the fixed-step default at the tested parameters, but does not establish a universal ranking.

## Mathematical textbook introduction

[Read the mathematical introduction (PDF)](docs/Textbook-Introduction.pdf) · [LaTeX source](docs/Textbook-Introduction.tex).

The companion develops the mathematical foundations, worked examples, figures, implementation changes and limitations.

[Open the worked Python tutorial](Tutorial.ipynb) in Jupyter from the repository root. Run the cells in order to reproduce the figure, investigate the assumptions and run the regression tests.
