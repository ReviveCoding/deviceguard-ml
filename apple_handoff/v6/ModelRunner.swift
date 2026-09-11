// UNCOMPILED INTERFACE EXAMPLE — XCODE_COMPILE = BLOCKED_EXTERNAL
import CoreML

final class ModelRunner {
    private let model: MLModel
    init(url: URL, configuration: MLModelConfiguration = .init()) throws {
        self.model = try MLModel(contentsOf: url, configuration: configuration)
    }
    func riskLogit(features: MLMultiArray) throws -> Double {
        precondition(features.count == 14)
        let input = try MLDictionaryFeatureProvider(dictionary: ["features": features])
        let output = try model.prediction(from: input)
        guard let value = output.featureValue(for: "risk_logit")?.multiArrayValue else { throw RunnerError.missingOutput }
        return value[0].doubleValue
    }
    enum RunnerError: Error { case missingOutput }
}
