# UBER Convertible Validation

This project validates a cash/equity tree for UBER's 0.875% 2028 convertible note against a bond-floor plus Black-Scholes baseline, an independent Longstaff-Schwartz Monte Carlo implementation, and hedge diagnostics.

## Headline result

A Tsiveriotis-Fernandes tree for Uber's 0.875% 2028 convertible agrees with closed-form Black-Scholes and an independent Longstaff-Schwartz Monte Carlo to within **0.4 points of par**. Daily delta hedging at matched volatility removes **more than 99% of variance** (residual standard deviation 0.23 points vs 9.3 unhedged over 40 trading days). In the model-risk budget, the issuer-call trigger proxy is the largest price driver (**+3.90 points** from 130% to 170%), ahead of a ±5-point volatility move (about 1.3 points). The only market evidence is Uber's rounded quarterly fair-value disclosures, so the study makes no mispricing claim.

![Tree vs LSM](reports/fig1_tree_vs_lsm.png)

## Main conclusions

- The no-call tree converges to the baseline and matches the closed-form Greeks.
- The LSM implementation stays within 0.4 points of the tree in every reported case, and the call-cost comparison differs by 0.11 points at 42.8% volatility. The gap grows with volatility and can exceed the Monte Carlo standard error; lattice error at N=150 and LSM regression bias are plausible sources.
- With an externally fixed volatility, the no-call baseline is the appropriate disclosure comparison; the immediate-call 130% case is a lower bound and sits below disclosure at most dates. The disclosures are consistent with a call cost well below that upper-bound assumption, but cannot identify a precise call cost and volatility simultaneously.
- Using realized volatility and realized volatility plus 4 points, the no-call model is inside the disclosure rounding band on 3 of 8 dates under either assumption; the immediate-call model is inside on 2 of 8. This is a weak single-issuer check, not a calibration result.
- The P&L attribution is descriptive, not evidence of mispricing or alpha. A stock-only benchmark has nearly the same correlation as the model.
- The hedge test is a self-consistency check: simulated stock paths use the same process as the model, so the result measures discretization and volatility mismatch rather than real-world hedge performance. The 40-day test ends before the December 5 call date.
- In the matched-vol tail diagnostic, 21.33% of the worst 5% of hedged outcomes reached the call-band proxy versus 10.10% of all paths. This supports, but does not prove, the call-band explanation for the left tail.

## Reproduce

Use the committed raw snapshots for the reported results. Several scripts select the latest raw file by filename, so downloading new data will change outputs.

```bash
export PYTHONPATH=src
for s in phase2_baseline phase2b_implied_vol phase3_tf_tree phase3b_call_sensitivity \
         own_iv phase3c_external_vol phase4_lsm phase6_greeks_check phase6_gamma_smooth phase6_greeks \
         phase6_hedge_sim phase7a_attribution phase7b_stress; do
  echo "== $s"
  python src/$s.py | tee logs/$s.txt
done
python src/make_figures.py
pytest -q
```

## Limitations and forward test

The model uses a node-level approximation to the 20-of-30-day trading trigger, a smoothed issuer-call band, a holder-conversion restriction, simplified rates, and no 98% trading-price test or make-whole provision. Fitch upgraded Uber's Long-Term Issuer Default Rating and its senior and convertible notes to BBB+ with a Positive Outlook on 2025-06-06. The BBB index proxy is therefore in the same broad rating category, but it is not Uber-specific and should not be presented as Uber's observed credit spread. The credit stress also uses an uncalibrated spread elasticity, a 15% spread cap, and an assumed recovery rate. This is a single-issuer study with weak market-price evidence. The forward-test protocol and committed input snapshot are in `reports/forward_test_protocol.md`.

### Market-price evidence and TRACE lookup

The TRACE/FINRA lookup was attempted and is closed for this project: **no verified CUSIP or TRACE symbol was found** for the 0.875% Convertible Senior Notes due 2028. The filed global-note form leaves the CUSIP and ISIN fields blank, and the FINRA Fixed Income lookup did not yield a verified match. A CUSIP appearing in another Uber filing belongs to the 0% Convertible Senior Notes due 2025 and was excluded. This is a research limitation, not evidence that the 2028 notes had no trades. Accordingly, the project does not claim a transaction-price comparison; its market evidence remains Uber's rounded quarterly fair-value disclosures. The CUSIP field in `terms/UBER_2028.yaml` remains null.

Fitch's June 6, 2025 rating action reports BBB+ for Uber's issuer rating and senior/convertible notes, with a Positive Outlook; this supports use of a BBB-category index as a broad comparator, not as an issuer-specific spread. The scheduled September 30, 2026 option-chain snapshot was not captured. The committed option snapshot is dated September 20, 2026 (captured 2026-09-19 19:34 UTC), and `src/log_option_chain.py` captures live chains rather than historical quotes, so the missed September 30 chain cannot be reconstructed from this source after the fact.

## Model-risk budget

Run `PYTHONPATH=src python src/phase2c_model_risk.py` to generate a one-factor-at-a-time price sensitivity table and tornado chart. The calculation holds the pre-registered 2026-09-18 volatility and BBB spread inputs fixed (42.8% and 0.95%) and varies volatility by +/- 5 points, spread by +/- 50 bp, the call-trigger proxy from 130% to 170%, recovery from 0% to 60%, and the risk-free curve by +/- 100 bp. Recovery sensitivities use a constant hazard `spread / (1 - recovery)` and recovery of par on the cash claim at default; the conversion/equity claim is extinguished on default. The default arrival is independent of the stock tree, so this is not a calibrated credit-equity model. Recovery assumptions are illustrative, not calibrated to UBER credit data. The call-trigger sweep is a model-risk stress, not a change to the indenture term or the pre-registered forward-test protocol.