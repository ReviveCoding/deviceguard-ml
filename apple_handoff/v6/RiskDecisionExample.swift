// UNCOMPILED POLICY EXAMPLE — threshold must come from governed configuration.
struct RiskDecision { let review: Bool; let probability: Double }
func decide(logit: Double, threshold: Double) -> RiskDecision {
    let probability = 1.0 / (1.0 + Foundation.exp(-logit))
    return RiskDecision(review: probability >= threshold, probability: probability)
}
