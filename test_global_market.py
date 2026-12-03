import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from engine import (parse_symbols, currency_unit, align_fx, convert_market_prices,
                    load_global_market, search_equities, optimise, trade_plan, reconcile)


class GlobalMarketTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range('2025-01-01', periods=160)
        d = self.dates
        self.close = {'IR':pd.Series(20., index=d), 'UK':pd.Series(2500., index=d),
                      'US':pd.Series(100., index=d)}
        self.adjusted = {s:p*.9 for s,p in self.close.items()}
        self.currencies = {'IR':'EUR','UK':'GBp','US':'USD'}
        self.fx = {'GBP':pd.Series(1.2,index=d), 'USD':pd.Series(np.linspace(.8,.9,len(d)),index=d)}

    def convert(self):
        return convert_market_prices(self.adjusted,self.close,self.currencies,self.fx,'EUR')

    def test_parse(self):
        self.assertEqual(parse_symbols(' rya.ir, SSE.L; sw\nSSE.L '),['RYA.IR','SSE.L','SW'])

    def test_units(self):
        self.assertEqual(currency_unit('GBp'),('GBP',.01))
        self.assertEqual(currency_unit('GBX'),('GBP',.01))
        self.assertEqual(currency_unit('GBP'),('GBP',1.))
        with self.assertRaises(ValueError): currency_unit(None)

    def test_conversion_and_adjusted_vs_close(self):
        prices,ref,meta,fx = self.convert()
        self.assertAlmostEqual(ref.UK.iloc[-1],30.)
        self.assertAlmostEqual(meta.loc['UK','Local_close'],25.)
        self.assertAlmostEqual(prices.UK.iloc[-1],27.)
        self.assertAlmostEqual(ref.US.iloc[-1],90.)
        self.assertAlmostEqual(prices.US.iloc[-1]/prices.US.iloc[0]-1,.125)
        self.assertAlmostEqual(ref.IR.iloc[-1],20.)
        self.assertTrue(np.allclose(ref.iloc[-1],meta.Local_close*meta.FX_base_per_local))

    def test_no_future_or_stale_fx(self):
        rates = pd.Series([1.2,1.3],index=pd.to_datetime(['2025-01-03','2025-01-10']))
        x = align_fx(rates,pd.to_datetime(['2025-01-02','2025-01-06','2025-01-09','2025-01-10']))
        self.assertTrue(pd.isna(x.iloc[0])); self.assertEqual(x.iloc[1],1.2)
        self.assertTrue(pd.isna(x.iloc[2])); self.assertEqual(x.iloc[3],1.3)

    def test_no_equity_forward_fill(self):
        self.adjusted['UK'] = self.adjusted['UK'].drop(self.dates[5])
        p,*_ = self.convert()
        self.assertNotIn(self.dates[5],p.index)

    def test_insufficient_data(self):
        self.adjusted['UK'] = self.adjusted['UK'].iloc[-100:]
        with self.assertRaisesRegex(ValueError,'127'): self.convert()

    def test_portfolio_and_orders(self):
        p,ref,meta,_ = self.convert()
        h = pd.Series(950/3,index=p.columns)/ref.iloc[-1]
        old = h*ref.iloc[-1]/1000
        scores = optimise(p,old,.03,.5,5,.01,'scipy')
        orders,nav,cash = trade_plan(ref,h,50,0,scores.Target_weight)
        self.assertAlmostEqual(nav,1000.)
        self.assertAlmostEqual(cash,30.,places=5)
        self.assertTrue(np.allclose(orders.Price,ref.iloc[-1]))
        self.assertTrue(np.allclose(orders.Order_value,orders.Order_shares*meta.Local_close*meta.FX_base_per_local))
        self.assertTrue((reconcile(orders,1).Status=='MATCHED').all())

    def test_yahoo_search_and_inverse_fx_mock(self):
        dates = pd.bdate_range(end=pd.Timestamp.now(tz='UTC').tz_localize(None).normalize()-pd.Timedelta(days=1),periods=160)
        class FakeTicker:
            def __init__(self,s): self.s=s
            def history(self,**kwargs):
                values={'IR':20.,'UK':2500.,'EURGBP=X':1/1.2}
                if self.s not in values: raise ValueError('not available')
                v=values[self.s]
                return pd.DataFrame({'Close':v,'Adj Close':v*.9},index=dates)
            def get_history_metadata(self):
                return {'currency':{'IR':'EUR','UK':'GBp'}[self.s],'instrumentType':'EQUITY'}
        def fake_search(*args,**kwargs):
            return types.SimpleNamespace(quotes=[{'symbol':'IR','quoteType':'EQUITY','shortname':'Irish equity'}, {'symbol':'GBP=X','quoteType':'CURRENCY'}])
        with patch.dict(sys.modules,{'yfinance':types.SimpleNamespace(Ticker=FakeTicker,Search=fake_search)}):
            self.assertEqual(search_equities('Irish')[0]['symbol'],'IR')
            self.assertEqual(len(search_equities('Irish')),1)
            p,ref,_,_ = load_global_market(['IR','UK'],'EUR')
            self.assertAlmostEqual(ref.UK.iloc[-1],30.)
            with self.assertRaisesRegex(ValueError,'BAD'): load_global_market(['IR','BAD'],'EUR')

if __name__ == '__main__': unittest.main()
