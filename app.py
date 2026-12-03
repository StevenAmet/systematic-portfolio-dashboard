import io
import math
import numpy as np
import pandas as pd
import streamlit as st
from engine import (TICKERS, demo_prices, optimise, trade_plan, reconcile,
                    parse_symbols, search_equities, load_global_market)

st.set_page_config(page_title='Systematic Portfolio Implementation', layout='wide')
st.title('Systematic Portfolio Implementation')
st.caption('Created by Steven Amet • Global equities • independent research prototype • simulated orders only • no broker connectivity')
st.caption('Hover over the small help icons and table column headings for definitions and examples. Each tab also has a short reading guide.')

# Centralised definitions: keep educational text independent of model calculations.
HELP = {
    'source': 'Synthetic demonstration uses reproducible invented prices, not real market history. Yahoo Finance downloads historical equity/ETF and FX data for your selected securities. Neither provides executable trade quotes.',
    'base': 'The currency in which portfolio values, returns and risk are measured. For example, an Irish investor can choose EUR even when holding USD or GBP shares. Historical FX movements then affect calculated returns.',
    'universe': 'The list of securities the optimiser is allowed to hold. The model does not search for the best stocks outside this list. Include different sectors and markets to allow diversification; at least two securities are required.',
    'search': 'Enter a company name (e.g. Ryanair) or Yahoo ticker (e.g. SSE.L). Search results can include multiple exchanges or share classes; choose the listing and currency you intend to use.',
    'listing': 'Select the specific exchange listing to add. Multiple listings may represent the same company, so adding both is not necessarily diversification.',
    'nav': 'Net asset value (NAV) is the total value of investments plus cash before new money enters or leaves. This prototype assumes 5% starting cash and divides the other 95% equally among selected stocks. Example: 1,000,000 NAV = 50,000 cash and 950,000 equities. Actual holdings are not imported.',
    'flow': 'Net external cash flow: subscriptions add investor money (positive); redemptions withdraw investor money (negative). Example: +100,000 on a starting NAV of 1,000,000 gives post-flow NAV of 1,100,000. A redemption of -100,000 gives 900,000. This is not an investment gain or loss.',
    'cash': 'Percentage of post-flow NAV to retain in cash after all intended orders fill. Example: 3% of 1,000,000 = 30,000 cash and 970,000 invested. This is a fixed target, not a minimum; risk aversion does not change it.',
    'cap': 'Maximum permitted allocation to any single security as a percentage of total post-flow NAV. A 25% cap limits one stock to 250,000 on 1,000,000 NAV. The minimum feasible cap is rounded up based on the number of stocks and cash target. A small universe may require a higher cap.',
    'risk': 'Coefficient on annualised portfolio variance (weights × covariance × weights). Higher values place greater emphasis on reducing estimated risk relative to six-month momentum and turnover. 0 removes the variance penalty; 5 is the model default; 20 gives a larger penalty. This is not a percentage, a risk rating or a volatility target. Weights can shift because of volatility, correlations and constraints. Cash is controlled separately.',
    'turnover': 'Penalty on the sum of absolute changes in stock weights. Higher values discourage trading away from current holdings. Example: a 10 percentage-point total absolute weight change at a penalty of 0.01 subtracts 0.001 from the objective. This is a model preference, not a broker fee or an actual transaction cost.',
    'solver': 'Numerical method used to solve the same constrained optimisation problem. CVXPY expresses the convex problem directly; SciPy uses SLSQP with auxiliary turnover variables. Results should generally be close, but numerical tolerances or multiple optimal solutions can produce differences.',
    'construction': 'Determines the desired percentage invested in each selected stock. The optimiser rewards six-month momentum, penalises annualised portfolio variance and discourages changes to existing weights. It must respect the cash target, maximum stock weight and long-only constraint.',
    'orders': 'Translates target weights into simulated BUY, SELL or HOLD instructions. The model compares the desired value of each holding against its current hypothetical value. Positive order values buy shares; negative values sell shares. No orders are sent to a broker.',
    'controls': 'Checks whether intended fully filled allocations satisfy the model constraints and reconcile to total NAV. The separate fill simulation compares planned orders with hypothetical executed quantities and highlights unfilled shares.',
    'data': 'Inspect the historical adjusted prices, currency conversions and valuation date used by the model. Download the Excel workbook to review the inputs, weights, orders and controls independently.',
    'currency': 'Allocation grouped by each security’s trading currency, with cash included in the portfolio base currency. This is not economic FX exposure: a company may earn revenue in many other currencies.',
    'fill': 'Percentage of every planned order assumed executed. At 100%, all intended orders are filled. At 75%, a planned buy of 100 shares fills 75 and leaves 25 unfilled; sells use negative signed shares. This is a simulation, not live execution.',
}

def columns_with_help(definitions):
    return {key: st.column_config.Column(label=label, help=description)
            for key, (label, description) in definitions.items()}

WEIGHT_HELP = {
    'Momentum_6m': ('6-month momentum', 'Adjusted price return over the last 126 common trading intervals, measured in the base currency. A positive value means the security gained value over that window. This backward-looking signal is not a forecast of the next six months.'),
    'Volatility_annual': ('Annualised volatility', 'Standard deviation of daily base-currency returns over up to 252 intervals, scaled by the square root of 252. Higher values indicate greater historical price variability, not a guaranteed future loss.'),
    'Current_weight': ('Current weight', 'Current hypothetical holding value divided by post-flow NAV, before trading. New subscriptions can dilute current weights; redemptions can increase them.'),
    'Target_weight': ('Target weight', 'Desired holding value divided by post-flow NAV, after optimisation. All target stock weights plus the cash target sum to 100%. A higher target than current weight normally requires buying.'),
}
ORDER_HELP = {
    'Price': ('Base-currency price', 'Latest common-date unadjusted daily close converted into the portfolio base currency per share; not an executable quote.'),
    'Existing_shares': ('Existing shares', 'Hypothetical shares currently held, derived from the assumed starting allocation and reference price.'),
    'Current_value': ('Current value', 'Existing shares multiplied by the base-currency reference price.'),
    'Target_weight': WEIGHT_HELP['Target_weight'],
    'Target_value': ('Target value', 'Post-flow NAV multiplied by target weight. The desired holding value after all intended orders fill.'),
    'Order_value': ('Order value (base)', 'Target value minus current value. Positive means buy; negative means sell.'),
    'Order_shares': ('Order shares', 'Order value divided by base-currency price. Positive shares are purchases; negative shares are sales. Fractional shares are allowed in this simulation.'),
    'Side': ('Side', 'BUY, SELL or HOLD, determined by the signed order value (with a small numerical tolerance).'),
    'Trading_currency': ('Trading currency', 'Major currency of the security’s exchange quote, such as GBP rather than GBp.'),
    'Local_close': ('Local close', 'Unadjusted daily closing price per share in major local currency units, before FX conversion.'),
    'FX_base_per_local': ('FX rate', 'Base currency units per one major local currency unit. Multiply the local closing price by this rate to obtain the base-currency price.'),
    'Order_value_local': ('Order value (local)', 'Signed order shares multiplied by the local closing price; expressed in the security’s major trading currency.'),
}
REC_HELP = {key: ORDER_HELP[key] for key in ('Side','Order_shares','Price','Trading_currency')}
REC_HELP.update({
    'Filled_shares': ('Filled shares', 'Signed planned shares multiplied by the selected simulated fill percentage.'),
    'Unfilled_shares': ('Unfilled shares', 'Planned shares minus simulated filled shares. Non-zero amounts remain outstanding.'),
    'Status': ('Status', 'MATCHED when the difference between planned and filled shares is within numerical tolerance; EXCEPTION otherwise.'),
    'Filled_value_base': ('Filled value (base)', 'Signed filled shares multiplied by the reference price in base currency.'),
})
META_HELP = {
    'Name': ('Security name', 'Company or fund name reported by the data provider.'),
    'Exchange': ('Exchange', 'Market on which this particular listing trades.'),
    'Quote_currency': ('Original quote unit', 'Vendor quote currency or minor unit, such as GBp for UK pence.'),
    'Currency': ('Major currency', 'Currency used after normalising minor quote units (e.g. GBP).'),
    'Quote_multiplier': ('Quote multiplier', 'Converts vendor quote units into major currency units: 0.01 for pence, 1 for ordinary major currency quotes.'),
    'Local_close': ORDER_HELP['Local_close'],
    'FX_base_per_local': ORDER_HELP['FX_base_per_local'],
    'Base_close': ORDER_HELP['Price'],
    'Reference_date': ('Reference date', 'Common valuation date used for all securities and simulated orders.'),
    'Latest_equity_date': ('Latest available close', 'Most recent daily equity observation returned by the provider; it may be later than the common valuation date.'),
}

with st.expander('How to use this dashboard', expanded=False):
    st.markdown("""**1. Select the investment universe** and base currency; load the prices if using Yahoo Finance.

**2. Set portfolio assumptions**: starting NAV, external cash flow, target cash and the stock weight cap.

**3. Set the model preferences**: risk aversion balances momentum against historical variance; turnover penalty discourages unnecessary changes.

**4. Review the target weights**, inspect the simulated buy/sell orders and test the reconciliation controls. Export the results to Excel if needed.

The portfolio starts from hypothetical equal-weight equity holdings and 5% cash. It is not a live portfolio, an investment recommendation or a backtest of strategy performance.""")

@st.cache_data(ttl=1800, show_spinner=False)
def load_prices(symbols, base):
    return load_global_market(symbols, base)

@st.cache_data(ttl=1800, show_spinner=False)
def find_stocks(query):
    return search_equities(query)

mode = st.sidebar.radio('Data source', ['Synthetic demonstration', 'Yahoo Finance (Global equities)'], help=HELP['source'])
if mode.startswith('Synthetic'):
    base = 'USD'
    prices = demo_prices()
    reference = prices.copy()
    fx_history = pd.DataFrame(1., index=prices.index, columns=prices.columns)
    metadata = pd.DataFrame({'Name':prices.columns, 'Exchange':'Synthetic',
        'Quote_currency':base, 'Currency':base, 'Quote_multiplier':1.,
        'Local_close':prices.iloc[-1].values, 'FX_base_per_local':1.,
        'Base_close':prices.iloc[-1].values, 'Reference_date':prices.index[-1],
        'Latest_equity_date':prices.index[-1]}, index=prices.columns)
    st.warning('Synthetic demonstration data: not real returns or investment recommendations.')
else:
    base = st.sidebar.selectbox('Portfolio base currency', ['EUR','USD','GBP','CHF','CAD','AUD','JPY'], help=HELP['base'])
    st.sidebar.subheader('Investment universe', help=HELP['universe'])
    if 'global_symbols' not in st.session_state:
        st.session_state.global_symbols = ', '.join(TICKERS)
    if 'stock_hits' not in st.session_state:
        st.session_state.stock_hits = []
    query = st.sidebar.text_input('Search company name or ticker', placeholder='e.g. Ryanair, SSE, Smurfit Westrock', help=HELP['search'])
    if st.sidebar.button('Search Yahoo Finance', help='Look up matching equity and ETF listings without changing your selected universe.'):
        st.session_state.stock_hits = []
        if not query.strip():
            st.sidebar.warning('Enter a company name or ticker.')
        else:
            try:
                with st.spinner('Searching Yahoo Finance...'):
                    st.session_state.stock_hits = find_stocks(query.strip())
                if not st.session_state.stock_hits:
                    st.sidebar.warning('No equities or ETFs found. Try a ticker or another name.')
            except Exception as exc:
                st.sidebar.error(f'Search unavailable: {exc}. You can still enter tickers manually.')
    hits = {h['symbol']: h for h in st.session_state.stock_hits}
    if hits:
        chosen = st.sidebar.selectbox('Matching listings', list(hits),
            format_func=lambda s: f"{hits[s]['name']} ({s}) · {hits[s]['exchange']}", help=HELP['listing'])
        if st.sidebar.button('Add selected stock', help='Append this listing to the editable ticker list, without duplicating existing symbols.'):
            st.session_state.global_symbols = ', '.join(dict.fromkeys(
                parse_symbols(st.session_state.global_symbols) + [chosen]))
    if st.sidebar.button('Clear portfolio', help='Remove all selected securities so you can build a new universe.'):
        st.session_state.global_symbols = ''
    if st.sidebar.button('Use original US universe', help='Restore the original ten demonstration US tickers.'):
        st.session_state.global_symbols = ', '.join(TICKERS)
    st.sidebar.text_area('Selected tickers (editable)', key='global_symbols',
        help='Enter comma-separated Yahoo Finance tickers, including exchange suffixes, or add search results.')
    symbols = parse_symbols(st.session_state.global_symbols)
    st.sidebar.caption(f'{len(symbols)} unique securities selected. Search by company name or enter tickers directly.')
    signature = (tuple(symbols), base)
    if st.sidebar.button('Load market data', type='primary', help='Download historical adjusted and unadjusted closes plus necessary FX rates. Reload after changing the selected tickers or base currency.'):
        st.session_state.pop('loaded_market', None)
        if len(symbols) < 2:
            st.sidebar.error('Select at least two different securities.')
        else:
            try:
                with st.spinner('Downloading equity and historical FX prices...'):
                    st.session_state.loaded_market = (signature, load_prices(tuple(symbols), base))
            except Exception as exc:
                st.error(f'Data retrieval failed: {exc}')
    loaded = st.session_state.get('loaded_market')
    if loaded is None or loaded[0] != signature:
        st.info('Choose your securities and base currency, then click Load market data.')
        st.stop()
    prices, reference, metadata, fx_history = loaded[1]
    st.warning('Historical adjusted closes are used for research; unadjusted daily closes are used for simulated orders. Neither is an executable quote. Holdings are hypothetical.')
    st.caption(f'Common valuation date: {prices.index[-1].date()} · {len(prices)} common daily observations · all portfolio values in {base}')

st.sidebar.subheader('Portfolio assumptions', help='Set the hypothetical starting balance, external money flows and investment constraints.')
nav0 = st.sidebar.number_input(f'Starting portfolio NAV ({base})', min_value=1000., value=1000000., step=10000., help=HELP['nav'])
flow = st.sidebar.number_input(f'Net subscription / redemption ({base})', value=0., step=10000., help=HELP['flow'])
buffer = st.sidebar.slider('Target cash (%)', 0, 30, 3, help=HELP['cash'])/100
# Ensure the default cap is feasible for small user-selected universes.
min_cap = max(5, math.ceil((1-buffer)*100/len(prices.columns)-1e-10))
cap = st.sidebar.slider('Maximum stock weight (%)', min_cap, 100, max(25,min_cap),
    help=HELP['cap'])/100
st.sidebar.subheader('Optimisation settings', help='These settings change how the model chooses target stock weights, not the available universe or cash target.')
risk = st.sidebar.slider('Risk aversion', 0.0, 20.0, 5.0, help=HELP['risk'])
penalty = st.sidebar.slider('Turnover penalty', 0.0, 0.10, 0.01, step=0.005, help=HELP['turnover'])
solver = st.sidebar.selectbox('Optimiser', ['cvxpy','scipy'], help=HELP['solver'])
if nav0+flow <= 0 or len(prices)<127:
    st.error('Insufficient data or non-positive post-flow NAV.'); st.stop()
# Hypothetical equal-weight holdings; use actual reference closes, not adjusted history.
cash = nav0*.05
holdings = pd.Series((nav0-cash)/len(prices.columns), index=prices.columns)/reference.iloc[-1]
current = holdings*reference.iloc[-1]/(nav0+flow)
try:
    scores = optimise(prices,current,buffer,cap,risk,penalty,solver)
    orders,nav,cash_after = trade_plan(reference,holdings,cash,flow,scores.Target_weight)
except Exception as exc:
    st.error(f'Cannot construct portfolio: {exc}'); st.stop()
# Preserve the original engine interface and enrich the display/export with local units.
orders['Trading_currency'] = metadata.Currency
orders['Local_close'] = metadata.Local_close
orders['FX_base_per_local'] = metadata.FX_base_per_local
orders['Order_value_local'] = orders.Order_shares * orders.Local_close
exposure = pd.DataFrame({'Currency':metadata.Currency, 'Current_weight':scores.Current_weight,
                         'Target_weight':scores.Target_weight}).groupby('Currency').sum()
# Include cash; current cash includes the subscription/redemption before trading.
if base not in exposure.index:
    exposure.loc[base] = 0.
exposure.loc[base,'Current_weight'] += (cash+flow)/nav
exposure.loc[base,'Target_weight'] += cash_after/nav
exposure = exposure.sort_index()
a,b,c,d = st.columns(4)
a.metric('Post-flow NAV',f'{base} {nav:,.0f}', help='Starting NAV plus net subscriptions/redemptions, before trading. The model assumes no trading costs.')
b.metric('Target cash',f'{base} {cash_after:,.0f}', help='Cash remaining after all intended orders are fully executed; equals the target cash percentage of post-flow NAV.')
c.metric('Gross traded value',f'{base} {orders.Order_value.abs().sum():,.0f}', help='Sum of absolute buy and sell values in base currency. This measures gross trading activity, not net cash flow or profit.')
d.metric('Orders',int((orders.Side!='HOLD').sum()), help='Number of securities with a simulated BUY or SELL instruction; HOLD rows are excluded.')
t1,t2,t3,t4 = st.tabs(['Portfolio construction','Rebalance & orders','Controls & reconciliation','Data & export'])
with t1:
    st.subheader('Portfolio construction', help=HELP['construction'])
    st.caption(f'Six-month momentum signal; annualised historical covariance; long-only allocation with cash and single-name constraints. Returns measured in {base}.')
    st.subheader('Current versus target weights', help='Compare the current hypothetical portfolio against the desired post-trade allocation. Weight differences determine the direction and size of simulated orders.')
    st.bar_chart(scores[['Current_weight','Target_weight']]*100,y_label='Weight (%)')
    st.dataframe(scores.style.format('{:.2%}'), column_config=columns_with_help(WEIGHT_HELP))
    # Display-only diagnostics using the same sample and covariance as the optimiser.
    returns = prices.dropna().sort_index().pct_change().dropna().tail(252)
    covariance = returns.cov().to_numpy() * 252 + np.eye(len(scores)) * 1e-8
    w_current = scores.Current_weight.to_numpy()
    w_target = scores.Target_weight.to_numpy()
    vol_current = math.sqrt(max(0., float(w_current @ covariance @ w_current)))
    vol_target = math.sqrt(max(0., float(w_target @ covariance @ w_target)))
    weight_change = scores.Target_weight - scores.Current_weight
    gross_weight_change = float(weight_change.abs().sum())
    st.subheader('Understanding the model result', help='Estimated portfolio volatility uses the same historical covariance matrix as the optimiser, including the small numerical stabiliser. Cash is assumed to have zero volatility and zero covariance. These are historical estimates, not forecasts.')
    m1,m2,m3 = st.columns(3)
    m1.metric('Current estimated volatility', f'{vol_current:.2%}', help='Annualised volatility of current equity weights measured against post-flow NAV, assuming cash has no volatility.')
    m2.metric('Target estimated volatility', f'{vol_target:.2%}', help='Annualised volatility of the optimised weights based on the same historical covariance. A larger risk aversion generally favours lower modelled variance, holding other inputs fixed.')
    m3.metric('Gross weight change', f'{gross_weight_change:.2%}', help='Sum of absolute differences between current and target stock weights. This is the exact weight-change quantity penalised by the optimiser; it counts buys and sells separately.')
    st.caption(f'At risk aversion {risk:g}, the objective subtracts {risk * vol_target**2:.4f} for target variance and {penalty * gross_weight_change:.4f} for turnover. These are objective-score units, not cash charges or expected losses.')
    with st.expander('What risk aversion actually does — model guide', expanded=True):
        st.markdown("""The model balances three competing objectives:

- **Momentum:** favours stocks that have performed strongly over the previous six months, measured in the portfolio base currency. Momentum is a historical signal, not a forecast of future returns.
- **Risk:** reduces estimated portfolio variance, taking into account individual stock volatility and correlations between stocks. Combining stocks that move differently can reduce overall portfolio risk.
- **Turnover:** discourages unnecessary buying and selling by penalising changes from the current stock weights.

The **risk aversion** setting determines how much importance the optimiser places on the second objective (risk) relative to momentum and turnover.""")
        st.table(pd.DataFrame({
            'Risk aversion': ['0', '1–3', '5', '10', '15–20'],
            'Model behaviour': [
                'No variance penalty; focuses on momentum and turnover.',
                'Relatively low emphasis on reducing portfolio risk.',
                'Original default setting; balances momentum, risk and turnover.',
                'Greater emphasis on reducing estimated portfolio risk.',
                'Strong emphasis on reducing estimated portfolio risk relative to momentum.'
            ]
        }))
        st.caption('Illustrative guide to this model’s settings, not standard industry risk ratings or guaranteed risk levels. A value of 5 means five times the annualised variance is subtracted from the objective; it does not mean 5% risk.')
        st.info(f'Your current risk aversion is {risk:g}. Estimated target portfolio volatility is {vol_target:.2%}, compared with {vol_current:.2%} for the current holdings. Target cash remains {buffer:.0%}.')
        st.markdown("""**Example:** suppose Ryanair has stronger six-month momentum than SSE but is also more volatile. Increasing risk aversion may reduce Ryanair’s target weight and increase SSE’s. The actual result depends on the entire portfolio, including correlations, turnover penalties and investment constraints.

**Try it yourself:** hold the other settings constant and change risk aversion from 0 to 5 to 20. Compare the target stock weights and estimated target volatility above. Individual stock weights can move in either direction, and binding constraints may leave weights unchanged.

A higher risk aversion does not automatically increase cash or guarantee smaller future losses. Cash is controlled by the target cash slider. A higher turnover penalty, meanwhile, discourages changes to current holdings, subject to the cash and concentration constraints.""")
        st.latex(r"\max_w\; w^T m-\lambda w^T\Sigma w-\gamma\sum_i |w_i-w_{i,0}|")
        st.caption('w = target stock weights; m = six-month momentum; Σ = annualised covariance; λ = risk aversion; γ = turnover penalty; w₀ = current weights. This is a momentum score, not a calibrated expected-return forecast.')
    st.subheader('Trading currency allocation', help=HELP['currency'])
    st.bar_chart(exposure*100,y_label='Weight (%)')
    st.dataframe(exposure.style.format('{:.2%}'), column_config=columns_with_help({'Current_weight': ('Current currency allocation', 'Sum of current weights by trading currency, including pre-trade cash in base currency.'), 'Target_weight': ('Target currency allocation', 'Sum of target weights by trading currency, including target cash in base currency.')}))
    st.caption('Includes base-currency cash; trading currency is not a measure of a company’s underlying economic FX exposure.')
with t2:
    st.subheader('Rebalance & orders', help=HELP['orders'])
    st.caption('Rebalancing means buying or selling securities to move from current holdings to the optimised target allocation.')
    order_formats = {c:'{:,.2f}' for c in orders.select_dtypes('number').columns}
    order_formats['Target_weight']='{:.2%}'
    order_formats['FX_base_per_local']='{:,.6f}'
    st.dataframe(orders.style.format(order_formats), column_config=columns_with_help(ORDER_HELP))
    st.caption(f'Price, Current_value, Target_value and Order_value are in {base}. Local_close and Order_value_local are in major trading currency units (e.g. pounds, not pence). Hypothetical fractional shares; excludes execution costs, lot sizes, taxes and slippage.')
with t3:
    st.subheader('Controls & reconciliation', help=HELP['controls'])
    fill = st.slider('Simulated fill percentage',0,100,100, help=HELP['fill'])/100
    rec = reconcile(orders,fill)
    rec['Trading_currency'] = metadata.Currency
    rec['Filled_value_base'] = rec.Filled_shares*rec.Price
    checks = pd.DataFrame({'Control':['Long only','Single-stock cap','Cash target','NAV reconciliation','FX conversion','Currency allocation total'],
        'Pass':[scores.Target_weight.min()>=-1e-5,scores.Target_weight.max()<=cap+1e-5,
        abs(cash_after/nav-buffer)<1e-5,abs(orders.Target_value.sum()+cash_after-nav)<.01,
        ((orders.Local_close*orders.FX_base_per_local-orders.Price).abs()<1e-7).all(),
        abs(exposure.Target_weight.sum()-1)<1e-5]})
    st.subheader('Portfolio validation checks', help='Checks refer to the intended fully filled portfolio. A pass means a numerical model condition is satisfied, not that the investment is safe or a trade has executed.')
    st.dataframe(checks,hide_index=True, column_config=columns_with_help({'Control': ('Control', 'Name of the model constraint or arithmetic validation.'), 'Pass': ('Pass', 'True if the numerical condition is met within tolerance; false otherwise.')}))
    with st.expander('What each control checks'):
        st.markdown("""**Long only:** no negative target stock weights.  
**Single-stock cap:** no target weight exceeds your chosen maximum.  
**Cash target:** final intended cash equals the chosen proportion of NAV.  
**NAV reconciliation:** target equity values plus intended cash equal post-flow NAV.  
**FX conversion:** local price multiplied by the FX rate equals base-currency price.  
**Currency allocation total:** target currency weights, including cash, sum to 100%.""")
    st.subheader('Simulated order reconciliation', help='Compares planned versus assumed filled quantities. An exception identifies an outstanding order amount, not necessarily a failure of the fully filled portfolio controls.')
    st.dataframe(rec, column_config=columns_with_help(REC_HELP))
    st.caption('Cash and NAV controls apply to the intended fully filled portfolio; reconciliation below simulates the selected fill rate.')
with t4:
    st.subheader('Data & export', help=HELP['data'])
    st.subheader('Historical performance comparison', help='Each security starts at 100 on the first common observation. A value of 120 represents a 20% increase in adjusted base-currency prices since then. These are security histories, not the returns of the optimised portfolio.')
    st.line_chart(prices/prices.iloc[0]*100)
    st.caption(f'Adjusted price history, rebased to 100 in {base}; common trading dates only.')
    st.subheader('Market data and currency audit', help='Inspect quote units, local closing prices, FX conversion rates and the common valuation date. Adjusted prices support signal and risk estimates; unadjusted closes support order sizing.')
    st.dataframe(metadata.style.format({'Local_close':'{:,.4f}','Base_close':'{:,.4f}','FX_base_per_local':'{:,.6f}'}), column_config=columns_with_help(META_HELP))
    assumptions = pd.DataFrame({'Item':['Data source','Base currency','NAV','Net flow','Target cash fraction','Max weight','Risk aversion','Turnover penalty','Method','Valuation date','FX convention','Limitations'],
        'Value':[mode,base,nav0,flow,buffer,cap,risk,penalty,solver,str(prices.index[-1].date()),'Base units per major local unit','Simulated fractional orders; no costs or live execution; common daily closes, non-synchronous markets']})
    output = io.BytesIO()
    with pd.ExcelWriter(output,engine='xlsxwriter') as writer:
        for name,frame in [('Weights',scores),('Orders',orders),('Reconciliation',rec),('Controls',checks),('Prices',prices),('Assumptions',assumptions),('Reference closes',reference),('Currency allocation',exposure),('Market metadata',metadata),('FX history',fx_history)]:
            frame.to_excel(writer,sheet_name=name)
            ws=writer.sheets[name]; ws.freeze_panes(1,1); ws.set_column(0,0,24); ws.set_column(1,len(frame.columns),19)
            if name in ('Weights','Currency allocation'):
                ws.set_column(1,len(frame.columns),19,writer.book.add_format({'num_format':'0.00%'}))
    st.download_button('Download Excel analysis',output.getvalue(),'systematic_portfolio.xlsx',mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', help='Export all ten original worksheets: weights, orders, reconciliation, controls, adjusted prices, assumptions, reference closes, currency allocation, market metadata and FX history.')
