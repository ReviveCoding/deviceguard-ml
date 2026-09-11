struct RiskDecision {
    let calibratedProbability: Double
    let review: Bool
}

// Replace this placeholder with the governed isotonic knot table exported from the
// candidate-specific calibration artifact and verify it against sealed fixtures.
func governedIsotonicCalibration(_ raw: Double) -> Double { raw }

func xgboostDecision(rawProbability: Double) -> RiskDecision {
    let calibrated = governedIsotonicCalibration(rawProbability)
    return RiskDecision(
        calibratedProbability: calibrated,
        review: calibrated >= 0.33536586165428167
    )
}
