# UBER Convertible Validation

This project validates a cash/equity tree for UBER's 0.875% 2028 convertible note against a bond-floor plus Black-Scholes baseline, an independent Longstaff-Schwartz Monte Carlo implementation, and hedge diagnostics.

## Main conclusions

- The no-call tree converges to the baseline and matches the closed-form Greeks.
- The LSM implementation agrees with the tree within Monte Carlo error; the 42.8% call-cost comparison is 4.59 points for the tree versus 4.70 for LSM.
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

The model uses a node-level approximation to the 20-of-30-day trading trigger, a smoothed issuer-call band, a holder-conversion restriction, simplified rates, and no 98% trading-price test or make-whole provision. The credit stress uses an uncalibrated spread elasticity, a 15% spread cap, a BBB index proxy, and an assumed recovery rate. This is a single-issuer study with weak market-price evidence. The forward-test protocol and committed input snapshot are in `reports/forward_test_protocol.md`.