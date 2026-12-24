import XCTest

@testable import mobile_ios

final class ConvertLogitToProbabilityTests: XCTestCase {
  func test_convertLogitToProbability() {
    XCTAssertEqual(convertLogitToProbability(logitValue: 0), 0.5)
    XCTAssertGreaterThan(convertLogitToProbability(logitValue: 5), 0.99)
  }
}
