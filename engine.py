"""Illustrative long-only portfolio implementation. No broker connections."""
import numpy as np
import pandas as pd

TICKERS = ['MSFT','AAPL','NVDA','GOOGL','AMZN','META','AVGO','JPM','XOM','JNJ']

def demo_prices():
    """Deterministic synthetic prices, not historical investment results."""
    rng = np.random.default_rng(42)
    common = rng.normal(.0003,.009,(504,1))
    noise = rng.normal(.0002,.013,(504,len(TICKERS)))
    return pd.DataFrame(100*np.exp(np.cumsum(common+noise,axis=0)),
                        index=pd.bdate_range('2024-01-02',periods=504),columns=TICKERS)

def optimise(prices, existing, cash_buffer=.03, max_weight=.25, risk_aversion=5., turnover_penalty=.01, solver='cvxpy'):
    """Maximise momentum signal less covariance risk and turnover costs.
    Pseudocode: validate data -> estimate scores/covariance -> constrain weights -> solve -> check feasibility.
    Existing weights are measured against post-flow NAV. All weights are fractions.
    """
    prices=prices.dropna().sort_index()
    if len(prices)<127 or prices.shape[1]<2 or (prices<=0).any().any():
        raise ValueError('Need at least 127 complete positive daily prices and two assets.')
    if not 0<=cash_buffer<1 or max_weight<=0 or max_weight*prices.shape[1]<1-cash_buffer-1e-8:
        raise ValueError('Infeasible cash and concentration constraints.')
    r=prices.pct_change().dropna().tail(252)
    mom=prices.iloc[-1]/prices.iloc[-127]-1
    cov=r.cov().to_numpy()*252 + np.eye(prices.shape[1])*1e-8
    alpha=mom.to_numpy()
    old=existing.reindex(prices.columns).fillna(0).to_numpy()
    n=len(old)
    if solver=='cvxpy':
        import cvxpy as cp
        w=cp.Variable(n)
        problem=cp.Problem(cp.Maximize(alpha@w-risk_aversion*cp.quad_form(w,cp.psd_wrap(cov))-turnover_penalty*cp.norm1(w-old)),[w>=0,w<=max_weight,cp.sum(w)==1-cash_buffer])
        problem.solve()
        if problem.status not in ('optimal','optimal_inaccurate') or w.value is None:
            raise ValueError(f'Optimisation failed: {problem.status}')
        weights=np.asarray(w.value)
    else:
        from scipy.optimize import minimize
        # Auxiliary variables linearise absolute turnover for the fallback solver.
        def obj(z):
            w,t=z[:n],z[n:]; return -alpha@w+risk_aversion*w@cov@w+turnover_penalty*t.sum()
        cons=[{'type':'eq','fun':lambda z:z[:n].sum()-(1-cash_buffer)},
              {'type':'ineq','fun':lambda z:z[n:]-(z[:n]-old)},
              {'type':'ineq','fun':lambda z:z[n:]+(z[:n]-old)}]
        start=np.full(n,(1-cash_buffer)/n)
        res=minimize(obj,np.r_[start,abs(start-old)],method='SLSQP',bounds=[(0,max_weight)]*n+[(0,None)]*n,constraints=cons,options={'ftol':1e-10,'maxiter':500})
        if not res.success: raise ValueError(res.message)
        weights=res.x[:n]
    if abs(weights.sum()-(1-cash_buffer))>1e-5 or weights.min()<-1e-5 or weights.max()>max_weight+1e-5:
        raise ValueError('Optimisation solution failed constraint validation.')
    return pd.DataFrame({'Momentum_6m':mom,'Volatility_annual':r.std()*np.sqrt(252),'Current_weight':old,'Target_weight':weights},index=prices.columns)

def trade_plan(prices, holdings, cash, flow, target):
    """Calculate hypothetical fractional-share orders and cash after fills.
    No transaction costs or slippage; all inputs must be in the same currency.
    """
    p=prices.iloc[-1].reindex(target.index); h=holdings.reindex(target.index).fillna(0)
    nav=float((h*p).sum()+cash+flow)
    if nav<=0 or (h<0).any() or (p<=0).any() or p.isna().any(): raise ValueError('Invalid holdings, prices or post-flow NAV.')
    out=pd.DataFrame({'Price':p,'Existing_shares':h,'Current_value':h*p,'Target_weight':target,'Target_value':target*nav})
    out['Order_value']=out.Target_value-out.Current_value
    out['Order_shares']=out.Order_value/p
    out['Side']=np.where(out.Order_value>1e-6,'BUY',np.where(out.Order_value< -1e-6,'SELL','HOLD'))
    cash_after=float(cash+flow-out.Order_value.sum())
    return out,nav,cash_after

def reconcile(orders, fill_fraction=1.):
    """Simulate fills, compare intended and executed shares; no live trade data."""
    if not 0<=fill_fraction<=1: raise ValueError('Invalid fill fraction')
    out=orders[['Side','Order_shares','Price']].copy()
    out['Filled_shares']=out.Order_shares*fill_fraction
    out['Unfilled_shares']=out.Order_shares-out.Filled_shares
    out['Status']=np.where(abs(out.Unfilled_shares)<1e-6,'MATCHED','EXCEPTION')
    return out

# Global market data (network access is required only by the Yahoo functions).

def parse_symbols(text):
    """Preserve Yahoo exchange suffixes; accept commas, whitespace and semicolons."""
    import re
    return list(dict.fromkeys(x.upper() for x in re.split(r'[,;\s]+', text.strip()) if x))


def currency_unit(quote_currency):
    """Return major currency and multiplier for a vendor's quoted price unit."""
    raw = str(quote_currency or '').strip()
    minor = {'GBp': 'GBP', 'GBX': 'GBP', 'GBx': 'GBP', 'ZAc': 'ZAR',
             'ZAC': 'ZAR', 'ILA': 'ILS', 'ILa': 'ILS'}
    if raw in minor:
        return minor[raw], 0.01
    if len(raw) != 3 or not raw.isalpha() or raw.upper() != raw:
        raise ValueError(f'Unsupported or missing quote currency: {raw!r}')
    return raw, 1.0


def daily_series(series):
    """Use exchange-local session dates, not UTC-converted midnight timestamps."""
    s = pd.to_numeric(series, errors='coerce').copy()
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    s = s[~s.index.duplicated(keep='last')].sort_index()
    return s.where(np.isfinite(s) & (s > 0)).dropna()


def align_fx(rate, dates, max_age_days=5):
    """Base currency units per local currency unit; no future data or stale FX."""
    rate = daily_series(rate)
    if rate.empty:
        raise ValueError('No valid FX observations.')
    return rate.reindex(pd.DatetimeIndex(dates), method='ffill',
                        tolerance=pd.Timedelta(days=max_age_days))


def convert_market_prices(adjusted, closes, quote_currencies, fx_rates, base):
    """Return aligned base-currency research prices, reference closes and audit data.

    fx_rates maps major currency to historical BASE per one unit of that currency.
    Only common equity session dates are used; no equity price is forward-filled.
    """
    adj, ref, local, rates, units = {}, {}, {}, {}, {}
    for symbol in adjusted:
        currency, scale = currency_unit(quote_currencies[symbol])
        a, c = daily_series(adjusted[symbol]), daily_series(closes[symbol])
        dates = a.index.intersection(c.index)
        if dates.empty:
            raise ValueError(f'{symbol}: no overlapping adjusted and close prices.')
        fx = (pd.Series(1., index=dates) if currency == base else
              align_fx(fx_rates[currency], dates))
        if pd.isna(fx.iloc[-1]):
            raise ValueError(f'{symbol}: FX missing or stale at latest equity observation.')
        adj[symbol] = a.reindex(dates) * scale * fx
        ref[symbol] = c.reindex(dates) * scale * fx
        local[symbol] = c.reindex(dates) * scale
        rates[symbol] = fx
        units[symbol] = (currency, scale)
    research = pd.DataFrame(adj).dropna().sort_index()
    references = pd.DataFrame(ref).reindex(research.index)
    if research.empty or references.isna().any().any():
        raise ValueError('No common complete equity and FX dates.')
    if len(research) < 127:
        raise ValueError(f'Only {len(research)} common observations; need at least 127.')
    date = research.index[-1]
    metadata = pd.DataFrame({s: {
        'Quote_currency': quote_currencies[s], 'Currency': units[s][0],
        'Quote_multiplier': units[s][1], 'Local_close': local[s].loc[date],
        'FX_base_per_local': rates[s].loc[date], 'Base_close': references.loc[date, s],
        'Reference_date': date, 'Latest_equity_date': daily_series(closes[s]).index[-1]
    } for s in research.columns}).T
    for col in ['Quote_multiplier','Local_close','FX_base_per_local','Base_close']:
        metadata[col] = pd.to_numeric(metadata[col])
    return research, references, metadata, pd.DataFrame(rates).reindex(research.index)


def search_equities(query, max_results=15):
    """Search Yahoo by name or symbol; return exchange-qualified equity/ETF results."""
    import yfinance as yf
    if not query.strip():
        return []
    hits = yf.Search(query.strip(), max_results=max_results, news_count=0).quotes
    result, seen = [], set()
    for hit in hits:
        symbol = hit.get('symbol')
        if not symbol or symbol in seen or hit.get('quoteType') not in ('EQUITY','ETF'):
            continue
        seen.add(symbol)
        result.append({'symbol': symbol,
                       'name': hit.get('longname') or hit.get('shortname') or symbol,
                       'exchange': hit.get('exchDisp') or hit.get('exchange') or 'Unknown exchange'})
    return result


def load_global_market(symbols, base='EUR', period='2y'):
    """Fetch daily Yahoo data. Adjusted history drives signals; close drives orders."""
    import yfinance as yf
    symbols = parse_symbols(','.join(symbols))
    if len(symbols) < 2:
        raise ValueError('Select at least two distinct tickers.')
    # Exclude today's potentially unfinished daily bars across exchanges.
    cutoff = pd.Timestamp.now(tz='UTC').tz_localize(None).normalize()
    adjusted, closes, currencies, names, exchanges = {}, {}, {}, {}, {}
    failures = []
    for symbol in symbols:
        try:
            ticker = yf.Ticker(symbol)
            history = ticker.history(period=period, interval='1d', auto_adjust=False,
                                     actions=False, raise_errors=True)
            meta = ticker.get_history_metadata()
            if meta.get('instrumentType') not in (None, '', 'EQUITY','ETF'):
                raise ValueError('Not an equity or ETF.')
            raw = meta.get('currency')
            currency_unit(raw)
            a = daily_series(history['Adj Close'])
            c = daily_series(history['Close'])
            a, c = a[a.index < cutoff], c[c.index < cutoff]
            if len(a) < 127 or len(c) < 127:
                raise ValueError('Fewer than 127 valid daily observations.')
            if (cutoff - c.index[-1]).days > 10:
                raise ValueError(f'Latest close is stale ({c.index[-1].date()}); check listing.')
            adjusted[symbol], closes[symbol], currencies[symbol] = a, c, raw
            names[symbol] = meta.get('longName') or meta.get('shortName') or symbol
            exchanges[symbol] = meta.get('fullExchangeName') or meta.get('exchangeName') or ''
        except Exception as exc:
            failures.append(f'{symbol}: {exc}')
    if failures:
        raise ValueError('Could not load all selected securities. ' + ' | '.join(failures))

    def pair_rate(source, dest):
        # Yahoo XXXYYY=X is YYY units per XXX. Try reciprocal if necessary.
        for pair, inverse in [(source+dest+'=X', False),(dest+source+'=X', True)]:
            try:
                h = yf.Ticker(pair).history(period=period, interval='1d',
                      auto_adjust=False, actions=False, raise_errors=True)
                r = daily_series(h['Close'])
                r = r[r.index < cutoff]
                if len(r) >= 127:
                    return 1/r if inverse else r
            except Exception:
                continue
        raise ValueError(f'No usable historical FX pair for {source}/{dest}.')

    fx = {}
    for currency in sorted({currency_unit(c)[0] for c in currencies.values()} - {base}):
        try:
            fx[currency] = pair_rate(currency, base)
        except ValueError:
            if 'USD' in (currency, base):
                raise
            # Triangulate via USD, with no look-ahead and bounded carry-forward.
            leg1, leg2 = pair_rate(currency, 'USD'), pair_rate('USD', base)
            dates = leg1.index.union(leg2.index).sort_values()
            fx[currency] = (align_fx(leg1, dates) * align_fx(leg2, dates)).dropna()
    prices, reference, metadata, fx_history = convert_market_prices(
        adjusted, closes, currencies, fx, base)
    if (cutoff - prices.index[-1]).days > 10:
        raise ValueError('Latest common valuation date is stale; check market data and FX.')
    metadata.insert(0, 'Name', pd.Series(names))
    metadata.insert(1, 'Exchange', pd.Series(exchanges))
    return prices, reference, metadata, fx_history
