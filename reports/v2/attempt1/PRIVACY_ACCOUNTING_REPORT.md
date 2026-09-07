# Privacy Accounting Report

The v1 mechanism is correctly described as **CUSTOMER-DAY CONTRIBUTION-BOUNDED
DP TELEMETRY**. v2 repeats that unit and separately implements a whole-simulated-
customer mechanism. The latter clips each customer to at most seven customer-days
and releases one complete daily-count vector with L2 sensitivity sqrt(7). It is
not an unrestricted use of every event from a customer.

Customer-day accounting: `{"best_rdp_order": 12.0, "contribution_bound": "one high-risk indicator per customer per day", "delta": 1e-06, "epsilon_rdp": 1.9999999999999998, "epsilon_target": 2.0, "l2_sensitivity": 1.0, "mechanism": "Gaussian", "neighboring_relation": "add/remove one simulated customer-day", "noise_stddev": 2.3825777026664166, "privacy_unit": "CUSTOMER_DAY", "releases": 1, "vector_query": "one release of the complete daily high-risk count vector"}`

Whole-user accounting: `{"best_rdp_order": 12.0, "composition": "single vector release; no repeated-release composition", "contribution_bound": "at most 7 customer-days per user", "delta": 1e-06, "epsilon_rdp": 1.9999999999999998, "epsilon_target": 2.0, "l2_sensitivity": 2.6457513110645907, "mechanism": "Gaussian", "neighboring_relation": "add/remove one simulated customer's clipped horizon", "noise_stddev": 6.303708080542932, "privacy_unit": "WHOLE_SIMULATED_CUSTOMER", "releases": 1, "vector_query": "one release of the complete daily high-risk count vector"}`

Mean absolute noise was 2.013 counts for customer-day
telemetry and 4.358 counts for the clipped whole-user vector.
Both experiments use stable simulated identity semantics and make no claim about
public benchmark or production identity.

![DP privacy/utility](figures/dp_privacy_utility.png)
