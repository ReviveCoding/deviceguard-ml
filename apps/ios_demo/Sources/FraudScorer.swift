import CoreML

enum FraudScorer {
    static let edgeFeatureOrder = [
        "amount", "log_amount", "hour_sin", "hour_cos", "customer_prior_count",
        "customer_prior_mean", "customer_prior_std", "amount_deviation",
        "customer_velocity_1h", "customer_velocity_24h", "terminal_prior_count",
        "new_terminal", "confirmed_fraud_rate", "distance_from_home"
    ]

    static func load(computeUnits: MLComputeUnits) throws -> MLModel {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        return try XGBoostBaseline(configuration: configuration).model
    }

    static func predict(model: MLModel, features: [String: Double]) throws -> MLFeatureProvider {
        let values = Dictionary(uniqueKeysWithValues: edgeFeatureOrder.map {
            ($0, MLFeatureValue(double: features[$0] ?? 0.0))
        })
        return try model.prediction(from: MLDictionaryFeatureProvider(dictionary: values))
    }
}
