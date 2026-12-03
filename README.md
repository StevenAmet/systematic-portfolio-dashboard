# Systematic Portfolio Implementation & Quantitative Development

Independent research prototype inspired by quantitative asset management workflows. Not a live trading system. Run `python -m pip install -r requirements.txt` then `python -m streamlit run app.py` from this folder. Run `python -m unittest -v` to test the engine.

## v0.1 scope
- Seeded synthetic market data or optional Yahoo Finance USD equity history.
- Six-month momentum signal and trailing daily return covariance.
- CVXPY long-only optimiser with risk aversion, turnover penalty, single-name and cash constraints. SciPy alternative.
- Hypothetical equal-weight opening holdings; adjustable subscriptions/redemptions.
- Fractional-share rebalance orders, pre-trade constraint checks and simulated post-trade fill reconciliation.
- Excel export (static analytical outputs, not linked formulas).

## Pseudocode and methodology
1. Load complete adjusted-close price series. Reject insufficient data.
2. Calculate six-month momentum and annualised covariance (252 trading days).
3. Solve max(momentum @ weights - risk_aversion * weights' covariance weights - turnover_penalty * sum(abs(weights - current_weights))) subject to nonnegative weights, a per-stock cap and sum(weights) = 1 - cash buffer.
4. Calculate post-flow NAV = opening securities value + cash + subscriptions less redemptions. Multiply target weights by NAV; subtract current position values. Divide the difference by reference price to calculate hypothetical shares to buy or sell.
5. Check limits and cash. Compare simulated fills with target orders; flag outstanding quantities.

This is an illustrative signal, not a calibrated expected-return model. No point-in-time fundamentals, benchmark attribution, backtesting, corporate actions ledger, real-time quotes, actual custody feeds, transaction costs or production connectivity. Negative flow may require selling holdings; the simple plan assumes simultaneous execution. Do not trade on this output.

## Next development stages
- SQLite audit trail then Snowflake adapter (user-supplied access); market/position/trade tables.
- Multi-factor point-in-time signals, benchmark-aware optimisation, turnover and transaction-cost constraints, walk-forward backtests.
- Actual holdings CSV import; FX conversion, lots, cash settlement, corporate actions, liquidity and ETF workflows.
- Trade lifecycle state machine, custodian reconciliation, logging, automated tests, alerts and code review.
- Performance attribution, risk dashboards, notebook with step-by-step explanations and formatted Excel reporting.

## Validation
SciPy engine tests use deterministic synthetic inputs. CVXPY test is automatically skipped if the package is absent. Live Yahoo connectivity and browser UI require local testing.
