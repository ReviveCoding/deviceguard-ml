import CoreML

enum ModelRunnerError: Error { case missingProbability }

struct ModelRunner {
    let model: MLModel

    func rawFraudProbability(_ input: MLFeatureProvider) throws -> Double {
        let output = try model.prediction(from: input)
        guard let probabilities = output.featureValue(for: "classProbability")?.dictionaryValue,
              let value = probabilities[1] as? NSNumber else {
            throw ModelRunnerError.missingProbability
        }
        return value.doubleValue
    }
}
