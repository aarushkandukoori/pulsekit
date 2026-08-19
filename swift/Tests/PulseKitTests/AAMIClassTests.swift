import XCTest
@testable import PulseKit

final class AAMIClassTests: XCTestCase {
    func testLabelOrderMatchesModelContract() {
        // beat_logits index order is frozen as N, S, V, F, Q.
        XCTAssertEqual(AAMIClass.allCases.map(\.label), ["N", "S", "V", "F", "Q"])
        XCTAssertEqual(AAMIClass.allCases.map(\.rawValue), [0, 1, 2, 3, 4])
    }

    func testLabelRoundTrip() {
        for beatClass in AAMIClass.allCases {
            XCTAssertEqual(AAMIClass(label: beatClass.label), beatClass)
        }
        XCTAssertNil(AAMIClass(label: "X"))
    }
}
