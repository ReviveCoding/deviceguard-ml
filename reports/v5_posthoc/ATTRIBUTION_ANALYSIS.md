# CatBoost Feature Attribution Diagnostics

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

| feature | n | mean_absolute_shap | mean_signed_shap | signed_shap_p10 | signed_shap_p50 | signed_shap_p90 | global_importance_rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TransactionAmt | 20000 | 0.5013 | -0.2156 | -0.9818 | -0.1877 | 0.5268 | 1 |
| ProductCD | 20000 | 0.3889 | -0.2107 | -0.4613 | -0.2938 | 0.3967 | 2 |
| R_emaildomain | 20000 | 0.356 | -0.2423 | -0.446 | -0.2973 | 0.2418 | 3 |
| card6 | 20000 | 0.3507 | -0.1351 | -0.4486 | -0.2747 | 0.4628 | 4 |
| P_emaildomain | 20000 | 0.3326 | -0.1194 | -0.6744 | -0.03453 | 0.3095 | 5 |
| card2 | 20000 | 0.2848 | -0.125 | -0.6254 | -0.03368 | 0.2727 | 6 |
| card1 | 20000 | 0.2789 | -0.158 | -0.5757 | -0.1182 | 0.2249 | 7 |
| addr1 | 20000 | 0.2756 | -0.1524 | -0.6515 | -0.05712 | 0.2213 | 8 |
| dist1 | 20000 | 0.2654 | -0.1661 | -0.7154 | 0.04644 | 0.1154 | 9 |
| card5 | 20000 | 0.1301 | -0.02016 | -0.2466 | 0.001429 | 0.1751 | 10 |
| card4 | 20000 | 0.114 | 0.006884 | -0.1847 | 0.04649 | 0.1501 | 11 |
| card3 | 20000 | 0.1093 | -0.07092 | -0.09589 | -0.05677 | -0.0001494 | 12 |
| dist2 | 20000 | 0.03739 | -0.003314 | -0.001804 | 0.01465 | 0.03303 | 13 |
| addr2 | 20000 | 0.001006 | -0.0009394 | -0.001559 | -0.0005892 | -0.0001103 | 14 |

Native SHAP values describe model attribution on a fixed label × time stratified sample. Feature drift and attribution drift are complementary indicators; neither is causal or sufficient alone.
