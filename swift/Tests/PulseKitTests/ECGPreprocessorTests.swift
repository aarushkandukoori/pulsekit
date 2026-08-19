import XCTest
@testable import PulseKit

final class ECGPreprocessorTests: XCTestCase {
    // MARK: - Z-normalization

    func testZNormalizationMatchesHandComputedValues() {
        // x = [1, 2, 3, 4]: mean 2.5, population variance 1.25,
        // std = 1.1180339887, (x - mean) / (std + 1e-8):
        let normalized = ECGPreprocessor.zNormalized([1, 2, 3, 4])
        let expected: [Float] = [-1.3416407, -0.4472136, 0.4472136, 1.3416407]
        XCTAssertEqual(normalized.count, expected.count)
        for (value, reference) in zip(normalized, expected) {
            XCTAssertEqual(value, reference, accuracy: 1e-6)
        }
    }

    func testZNormalizationOfConstantSignalIsZero() {
        // std = 0, so the epsilon denominator applies and (x - mean) == 0.
        for value in ECGPreprocessor.zNormalized([Float](repeating: 3.25, count: 360)) {
            XCTAssertEqual(value, 0)
        }
    }

    func testZNormalizedOutputHasZeroMeanUnitVariance() {
        let strip = SyntheticECG.strip(rrIntervals: [0.8, 0.8])
        let normalized = ECGPreprocessor.normalizedWindow(in: strip.samples, centeredOn: strip.rPeaks[1])
        let mean = normalized.reduce(0, +) / Float(normalized.count)
        let variance = normalized.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(normalized.count)
        XCTAssertEqual(mean, 0, accuracy: 1e-5)
        XCTAssertEqual(variance, 1, accuracy: 1e-3)
    }

    // MARK: - Window extraction

    func testWindowCentersRPeakAtIndex180() {
        let ramp = (0..<1000).map(Float.init)
        let window = ECGPreprocessor.window(in: ramp, centeredOn: 500)
        XCTAssertEqual(window.count, 360)
        XCTAssertEqual(window[180], 500) // signal[r] at the center
        XCTAssertEqual(window[0], 320)   // signal[r - 180]
        XCTAssertEqual(window[359], 679) // signal[r + 179]
    }

    func testWindowReflectsAtSignalStart() {
        // For r = 0, window index k maps to signal index k - 180; negative
        // indices reflect without repeating the edge: -i -> i.
        let ramp = (0..<1000).map(Float.init)
        let window = ECGPreprocessor.window(in: ramp, centeredOn: 0)
        XCTAssertEqual(window[180], 0)   // the R-peak itself
        XCTAssertEqual(window[179], 1)   // signal[-1] -> signal[1]
        XCTAssertEqual(window[178], 2)   // signal[-2] -> signal[2]
        XCTAssertEqual(window[0], 180)   // signal[-180] -> signal[180]
    }

    func testWindowReflectsAtSignalEnd() {
        // For n = 1000, indices past the end reflect: g -> 2*(n-1) - g.
        let ramp = (0..<1000).map(Float.init)
        let window = ECGPreprocessor.window(in: ramp, centeredOn: 999)
        XCTAssertEqual(window[180], 999)
        XCTAssertEqual(window[181], 998) // signal[1000] -> signal[998]
        XCTAssertEqual(window[359], 820) // signal[1178] -> signal[820]
    }

    func testWindowOnShortSignalReflectsRepeatedly() {
        // A signal shorter than the window forces multiple reflections; the
        // mapping must stay within bounds and remain symmetric about index 0.
        let short: [Float] = [10, 20, 30]
        let window = ECGPreprocessor.window(in: short, centeredOn: 1)
        XCTAssertEqual(window.count, 360)
        XCTAssertEqual(window[180], 20)
        // Reflection of [10, 20, 30] has period 4: ..., 30, 20, 10, 20, 30, 20, 10, ...
        XCTAssertEqual(window[181], 30)
        XCTAssertEqual(window[182], 20)
        XCTAssertEqual(window[183], 10)
        XCTAssertTrue(window.allSatisfy { [10, 20, 30].contains($0) })
    }
}
