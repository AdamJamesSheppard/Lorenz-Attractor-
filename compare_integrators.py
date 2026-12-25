"""Reproducible, finite-time comparison; DOP853 is a numerical reference."""
import numpy as np
from scipy.integrate import solve_ivp
from LorenzAttractor import Lorenz

def comparison(output="integrator_comparison.svg"):
    import matplotlib.pyplot as plt
    l = Lorenz()
    l.initialXvalue = l.initialYvalue = l.initialZvalue = 1.0
    f = lambda t,u: [l.xt(*u,t), l.yt(*u,t), l.zt(*u,t)]
    T = 1.0
    ref = solve_ivp(f, (0,T), [1.,1.,1.], method="DOP853", rtol=1e-12, atol=1e-14)
    if not ref.success:
        raise RuntimeError(ref.message)
    ns = np.array([25,50,100,200,400])
    errors = {}
    for method in ("Runge_Kutta_Approximation","PredictorCorrector"):
        errors[method] = [np.linalg.norm(np.array(getattr(l,method)(l.xt,l.yt,l.zt,int(n),T)[:3])[:,-1]-ref.y[:,-1]) for n in ns]
    fig, ax = plt.subplots(figsize=(7.5,4.5),layout="constrained")
    for method, err in errors.items():
        ax.loglog(T/ns, err, "o-", label={"Runge_Kutta_Approximation":"RK4","PredictorCorrector":"AB4–AM4"}[method])
    ax.loglog(T/ns, errors["Runge_Kutta_Approximation"][0]*(ns[0]/ns)**4, "--", label="Fourth-order slope guide")
    ax.set(xlabel="Timestep h",ylabel="Endpoint Euclidean error",title="Lorenz-63: numerical error at t = 1")
    ax.grid(alpha=.25,which="both");ax.legend()
    fig.savefig(output);plt.close(fig)
    return errors

if __name__ == "__main__":
    print(comparison())
