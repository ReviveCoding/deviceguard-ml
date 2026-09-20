# Transaction-amount-weighted capture

**POSTHOC_DIAGNOSTIC**. Sealed controlled EDGE decision: `INCONCLUSIVE_EDGE`. Sealed distillation decision: `INCONCLUSIVE_DISTILLATION`. No model selection, threshold, or model artifact changed.

At CatBoost's frozen global 1% legitimate-friction threshold, the existing POLICY-bin table partitions 59,054 locked transactions and 2,213 fraud transactions. Count capture is 13.5563%. Captured fraud TransactionAmt is 27123.890 of 341453.352 total fraud TransactionAmt, or 7.9437%. Legitimate TransactionAmt routed to review is 40819.733. TransactionAmt has no assigned currency here and is not observed loss, prevented loss, dollars saved, or business impact. The existing `AMOUNT_VALUE_DIAGNOSTICS.md` contains POLICY-derived amount-bin detail; FIT-derived P50/P90/P99 bands require absent FIT and locked row-level inputs. See the [count versus amount capture figure](figures/count_vs_amount_capture.png).
