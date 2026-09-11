# Model Contract

Input is one Float32 tensor named `features`, shape `[1, 14]`, in this exact order: TransactionAmt, ProductCD, card1, card2, card3, card4, card5, card6, addr1, addr2, dist1, dist2, P_emaildomain, R_emaildomain. The compact output `risk_logit` is a logit; apply sigmoid before interpreting score. Use the frozen FIT mean/std from the runtime standardizer. The logistic artifact exposes 14 named Double inputs and classifier outputs.
