# Xcode validation checklist

- Confirm artifact SHA-256 and exact feature order.
- Compile `ModelRunner.swift` and `RiskDecisionExample.swift` in the target app.
- Execute fixed vectors and compare raw score, calibrated score, and decision with sealed fixtures.
- Test missing/non-finite input rejection and class-probability key handling.
- Record OS, hardware, Xcode, Core ML, compute-unit, latency, memory, and energy metadata.
- Do not mark runtime PASS until macOS/iOS evidence is sealed.
