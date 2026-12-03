import unittest
import importlib.util
import pandas as pd
from engine import demo_prices, optimise, trade_plan, reconcile

class EngineTests(unittest.TestCase):
    def run_solver(self, solver):
        p=demo_prices(); h=pd.Series(95000.,index=p.columns)/p.iloc[-1]
        s=optimise(p,h*p.iloc[-1]/1020000,solver=solver)
        self.assertAlmostEqual(s.Target_weight.sum(),.97,places=5)
        self.assertLessEqual(s.Target_weight.max(),.25001)
        o,nav,cash=trade_plan(p,h,50000,20000,s.Target_weight)
        self.assertAlmostEqual(nav,1020000,places=4)
        self.assertAlmostEqual(cash/nav,.03,places=5)
        self.assertTrue((reconcile(o).Status=='MATCHED').all())
        self.assertTrue((reconcile(o,.5).Status=='EXCEPTION').any())
    def test_scipy(self): self.run_solver('scipy')
    @unittest.skipUnless(importlib.util.find_spec('cvxpy'),'CVXPY not installed')
    def test_cvxpy(self): self.run_solver('cvxpy')
    def test_infeasible(self):
        p=demo_prices()
        with self.assertRaises(ValueError): optimise(p,p.iloc[-1]*0,max_weight=.01,solver='scipy')
if __name__=='__main__': unittest.main()
