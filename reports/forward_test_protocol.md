Instrument: UBER 0.875% 2028 converts (terms/UBER_2028.yaml).
Prediction (tag forward-test-v1): 112.3 to 117.4 % of par at S=70.50, IV 42.8%, BBB OAS 0.95%.
That is a method fixed in advance, not a forecast of the 9/30 price.
Test: rerun src/own_iv.py unchanged with 2026-09-30 inputs (close, 2028-12-15 chain,
FRED curve and BBB OAS), then compare with the fair value in the Q3 10-Q divided by the
principal stated there. Pass if the disclosed value is within [model_low - 2.9, model_high + 2.9].
Report the result before changing any code.