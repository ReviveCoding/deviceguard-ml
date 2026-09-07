# Fraud Threat Model

The protected asset is a low-friction transaction decision informed by local
state. The attacker is represented only through defensive, controlled changes
to simulated events. No operational fraud instructions are produced.

Known training mechanisms are compromised-terminal behavior, amount-tail
events, and velocity bursts. Frozen future-only mechanisms are low-and-slow
activity and behavior switches. Adaptive stress moves fraudulent amounts
toward customer norms and reduces distance novelty. These labels describe
generator mechanisms, not real fraud families.

The principal system failures are cold customers, new terminals, behavior
switches, amount tails, bursts, slow fraud, missing context, delayed labels,
novel mechanisms, prior shift, feature corruption, model disagreement,
calibration failure, conversion/parity failure, runtime regression, trigger
failure, and rollback failure. Controls include strict event-time state,
feature-contract hashes, calibrated policies, drift/action monitoring,
champion/challenger bindings, shadow replay, and deterministic rollback.

The locked failure is policy transfer: a threshold chosen at roughly 1%
friction produced 3.50% locked legitimate friction. This is an availability and
customer-experience risk even though novel-fraud capture improved.
