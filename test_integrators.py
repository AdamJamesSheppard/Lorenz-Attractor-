import unittest
import numpy as np
from LorenzAttractor import Lorenz
class TestIntegrators(unittest.TestCase):
    def test_time_and_invariant(self):
        l= Lorenz()
        l.initialXvalue=l.initialYvalue=0.;l.initialZvalue=2.
        for method in (l.Runge_Kutta_Approximation,l.PredictorCorrector):
            x,y,z,t=method(l.xt,l.yt,l.zt,100,1.)
            self.assertEqual(len(t),101)
            self.assertEqual(t[-1],1.)
            np.testing.assert_allclose(x,0.)
            np.testing.assert_allclose(y,0.)
            np.testing.assert_allclose(z,2*np.exp(-l.beta*t),atol=2e-7)
    def test_projection(self):
        l=Lorenz()
        self.assertEqual(l.DrawToScreen(-30,30,-30,30,-30,30,600,400),(0.,0.))
        self.assertEqual(l.DrawToScreen(30,-30,-30,30,-30,30,600,400),(600.,400.))
