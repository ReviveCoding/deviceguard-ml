import CoreML
import XCTest
@testable import DeviceGuardDemo

final class DeviceGuardDemoTests: XCTestCase {
    func testModelLoadsAndPredicts() throws {
        let model = try FraudScorer.load(computeUnits: .cpuOnly)
        let zeros = Dictionary(uniqueKeysWithValues: FraudScorer.edgeFeatureOrder.map { ($0, 0.0) })
        let result = try FraudScorer.predict(model: model, features: zeros)
        XCTAssertFalse(result.featureNames.isEmpty)
    }
}
