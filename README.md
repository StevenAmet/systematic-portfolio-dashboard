# 🌍 Systematic Portfolio Implementation Dashboard

🔗 **Live dashboard:** [https://systematic-portfolio-dashboard-sa.streamlit.app/](https://systematic-portfolio-dashboard-sa.streamlit.app/)

An interactive Python and Streamlit dashboard designed to simulate the **systematic investment management and portfolio implementation** process within an asset management firm.

The application combines global market data, quantitative portfolio optimisation, momentum investing, multi-currency risk analysis, portfolio rebalancing, simulated trade generation and investment controls in a single platform.

**Author:** Steven Amet  
**Version:** 3.1

---

## 🚀 Features

### 🌐 Global Investment Universe
- Search for equities and ETFs by company name or ticker using Yahoo Finance.
- Build a custom investment universe across Irish, UK, European, US and other supported markets.
- Select specific exchange listings or enter tickers manually.
- Access historical daily market data or use a reproducible synthetic demonstration portfolio.
- Automatically validate selected securities and historical data availability.

### 💱 Multi-Currency Portfolio Management
- Select EUR, USD, GBP, CHF, CAD, AUD or JPY as the portfolio base currency in Yahoo Finance mode.
- Automatically identify each security's trading currency and retrieve historical FX rates.
- Convert historical security prices and reference closing prices into the portfolio base currency.
- Normalise minor currency units, including UK share prices quoted in pence (GBp).
- Compare current and target allocations by trading currency, including cash.
- Review FX conversion rates, exchange details and the common valuation date.

### 📊 Quantitative Portfolio Construction
- Calculate six-month price momentum and annualised historical volatility.
- Estimate an annualised covariance matrix to capture relationships between securities.
- Optimise long-only portfolio weights using CVXPY or SciPy (SLSQP).
- Apply configurable cash targets, individual security weight limits, risk aversion and turnover penalties.
- Compare current and optimised portfolio weights through interactive charts and tables.
- Display current and target estimated portfolio volatility and gross weight changes.

### 🔄 Portfolio Rebalancing & Trade Implementation
- Calculate post-flow net asset value (NAV) following subscriptions or redemptions.
- Translate optimised target weights into hypothetical BUY, SELL and HOLD instructions.
- Calculate existing shares, current holding values, target values, order quantities and order values.
- Display trade values in both the portfolio base currency and each security's local trading currency.
- Calculate target cash and gross traded value.

### ✅ Investment Controls & Reconciliation
- Validate long-only allocations and individual security concentration limits.
- Verify target cash and reconcile intended target holdings to post-flow NAV.
- Check FX conversion calculations and total currency allocation.
- Simulate partial order fills from 0% to 100%.
- Identify matched orders and outstanding quantities through reconciliation exceptions.

### 🎓 Interactive Educational Guidance
- Hover over help icons beside portfolio inputs, metrics and section headings.
- View detailed definitions within table column tooltips.
- Access an expandable model guide explaining momentum, risk aversion and turnover.
- Understand how changing the optimisation settings affects target weights and estimated portfolio volatility.
- Review the mathematical optimisation objective, its assumptions and practical examples.

### 📈 Visualisation & Excel Export
- Current versus target portfolio weights.
- Current versus target trading currency allocations.
- Historical adjusted base-currency prices rebased to 100.
- Download a formatted Excel workbook containing ten worksheets for independent analysis and review.

---

## 🧠 How the Optimisation Model Works

The model balances three competing objectives:

- **Momentum:** favours securities that have performed strongly over the previous six months, measured in the portfolio base currency.
- **Risk:** reduces estimated portfolio variance, taking into account individual security volatility and correlations between securities.
- **Turnover:** discourages unnecessary buying and selling by penalising changes from current portfolio weights.

The objective is to maximise the momentum score while minimising the weighted penalties for estimated portfolio variance and turnover.

$$
\max_w \; w^T m - \lambda w^T \Sigma w - \gamma \sum_i |w_i-w_{i,0}|
$$

| Variable | Description |
|---|---|
| `w` | Target portfolio weights |
| `m` | Six-month momentum signal |
| `Σ` | Annualised historical covariance matrix |
| `λ` | Risk aversion coefficient |
| `γ` | Turnover penalty coefficient |
| `w₀` | Current security weights measured against post-flow NAV |

### Portfolio Constraints

- Long-only security weights: no short selling.
- Maximum individual security weight: configurable concentration limit.
- Total security weights must equal 100% minus the target cash allocation.
- The minimum feasible weight cap adjusts to the number of selected securities and the cash target.

### Understanding Risk Aversion

Risk aversion controls how strongly the optimiser penalises estimated portfolio variance relative to momentum and turnover.

| Risk aversion | Illustrative model behaviour |
|---:|---|
| 0 | No variance penalty; focuses on momentum and turnover |
| 1–3 | Relatively low emphasis on reducing portfolio risk |
| 5 | Default model setting |
| 10 | Greater emphasis on reducing estimated portfolio risk |
| 15–20 | Strong emphasis on reducing estimated portfolio risk relative to momentum |

For example, if Ryanair has stronger momentum than SSE but is also more volatile, increasing risk aversion may reduce Ryanair's target weight and increase SSE's. The result depends on the full covariance matrix, turnover penalty and portfolio constraints.

These values are model coefficients, not standard industry risk ratings. A risk aversion of 5 means five times the annualised portfolio variance is subtracted from the objective; it does not mean 5% risk. Increasing risk aversion does not automatically increase cash or guarantee smaller future losses.

### Understanding the Turnover Penalty

The turnover penalty discourages changes to current portfolio weights. A higher setting generally favours retaining existing holdings, subject to investment constraints. It represents a model preference rather than an actual brokerage fee or transaction cost.

---

## ⚙️ Portfolio Inputs

| Input | Default | Description |
|---|---|---|
| Data source | Synthetic demonstration | Reproducible synthetic data or Yahoo Finance global equities and ETFs |
| Base currency | EUR in Yahoo mode; USD in demo mode | Currency used to measure portfolio values and returns |
| Starting portfolio NAV | 1,000,000 | Total initial value of investments and cash |
| Net subscription / redemption | 0 | Positive for incoming investor funds; negative for withdrawals |
| Target cash | 3% | Cash allocation after all intended orders are filled |
| Maximum stock weight | 25%, or higher if required for feasibility | Maximum allocation to an individual security |
| Risk aversion | 5 | Penalty coefficient on annualised portfolio variance |
| Turnover penalty | 0.01 | Penalty coefficient on absolute security weight changes |
| Optimiser | CVXPY | CVXPY or SciPy (SLSQP) solver |
| Simulated fill percentage | 100% | Proportion of planned shares assumed to execute |

Starting holdings are hypothetical: 95% of the starting NAV is allocated equally across the selected securities and 5% is held in cash. Actual holdings are not imported.

---

## 🖥️ Dashboard Walkthrough

### 1. Portfolio Construction
- Review six-month momentum, annualised security volatility and current versus target weights.
- Compare current and optimised portfolio volatility using the same historical covariance estimates.
- Review gross weight changes and the interactive risk-aversion guide.
- Inspect current and target trading currency allocations.

### 2. Rebalance & Orders
- Review simulated orders required to move from current holdings to target allocations.
- Inspect reference prices, quantities, buy/sell directions and local and base-currency trade values.

### 3. Controls & Reconciliation
- Check whether intended fully filled allocations satisfy the model constraints.
- Adjust the simulated fill rate and identify unfilled quantities or reconciliation exceptions.

### 4. Data & Export
- Review historical security performance and market data metadata.
- Inspect trading currencies, local closing prices, FX rates and the common valuation date.
- Export the complete analysis to Excel.

---

## 📂 Excel Workbook

The downloadable workbook contains the following worksheets:

| Worksheet | Contents |
|---|---|
| Weights | Momentum, annualised volatility, current and target weights |
| Orders | Simulated trade instructions, prices, quantities and values |
| Reconciliation | Planned, filled and unfilled shares and exception status |
| Controls | Portfolio constraint and arithmetic validation checks |
| Prices | Historical adjusted prices in the base currency |
| Assumptions | Model settings, valuation date and limitations |
| Reference closes | Historical unadjusted closing prices in the base currency |
| Currency allocation | Current and target allocations by trading currency |
| Market metadata | Quote currencies, exchanges, local prices and FX rates |
| FX history | Historical base-currency conversion rates by security |

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive dashboard and user interface |
| Pandas | Financial data processing and analysis |
| NumPy | Numerical calculations and matrix operations |
| Yahoo Finance / yfinance | Historical equity, ETF and FX market data |
| CVXPY | Convex portfolio optimisation |
| SciPy | Alternative constrained optimisation using SLSQP |
| XlsxWriter | Formatted Excel workbook generation |
| pytest | Automated unit testing and model validation |

---

## 📁 Project Structure

```text
systematic-portfolio-dashboard/
├── app.py                  # Streamlit dashboard and interactive guidance
├── engine.py               # Market data, optimisation, orders and reconciliation
├── test_engine.py          # Original quantitative engine tests
├── test_global_market.py   # Global market data and currency conversion tests
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## 💻 Run Locally

Clone the repository or download the project files. Open a terminal in the project folder (including a JupyterLab terminal) and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the dashboard:

```bash
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## 🧪 Testing & Model Validation

The project includes separate tests for core portfolio calculations and global market data processing. These cover areas such as optimisation constraints, order reconciliation, ticker parsing, FX conversion, currency units, data alignment and missing or stale data handling.

If pytest is not installed, install it separately:

```bash
python -m pip install pytest
```

Run the test suite from the project folder:

```bash
python -m pytest -v
```

Pytest is needed for automated testing but is not required to run the Streamlit dashboard.

---

## 📌 Use Cases

- Systematic equity portfolio construction and implementation.
- Quantitative investment research and momentum-based allocation.
- Multi-currency portfolio monitoring and risk analysis.
- Portfolio rebalancing, cash flow management and trade simulation.
- Investment operations, controls and reconciliation demonstrations.
- Educational exploration of portfolio optimisation and risk-return trade-offs.

## ⚠️ Model Assumptions & Limitations

- This is an independent research and educational prototype, not a live investment management system or investment recommendation.
- Yahoo Finance supplies historical daily data, not executable market quotes. Coverage, listing information and availability depend on the provider.
- The model requests approximately two years of daily history and requires at least 127 complete common observations across the selected securities. Global exchange holidays and non-synchronous closing times can affect alignment.
- Historical adjusted closing prices are used for momentum and risk estimates; unadjusted daily closing prices are used for simulated order sizing.
- Momentum is backward-looking and is not a calibrated forecast of future returns. Historical covariance and estimated volatility do not guarantee future risk levels.
- Trading currency allocation is not the same as a company's underlying economic FX exposure. The model does not execute FX hedges.
- Cash is assumed to have zero volatility and zero covariance with securities.
- Starting holdings, order quantities and fills are hypothetical. Fractional shares are permitted, and transaction costs, taxes, lot sizes and slippage are excluded.
- Portfolio controls validate the intended fully filled allocation; they do not prove that trades have executed or that the portfolio is safe.
- The historical comparison chart displays individual security histories, not a backtest of the optimised strategy.
- No broker connectivity, live order routing or real-money execution is provided.

---

**Developed by Steven Amet | Quantitative Finance • Systematic Investing • Portfolio Analytics • Investment Risk**
