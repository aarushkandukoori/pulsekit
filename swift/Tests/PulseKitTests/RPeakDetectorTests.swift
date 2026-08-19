import XCTest
@testable import PulseKit

final class RPeakDetectorTests: XCTestCase {
    /// ±50 ms at 360 Hz.
    private let tolerance = 18

    /// Mirrors the bundled demo strip: normal rhythm, a bradycardic middle
    /// segment, then normal again. The detector must find at least 95% of the
    /// known beats within ±50 ms.
    func testFindsSyntheticBeatsWithinTolerance() {
        let rr = SyntheticECG.rrIntervals(bpm: 72, beats: 14)
            + SyntheticECG.rrIntervals(bpm: 42, beats: 8, seed: 8)
            + SyntheticECG.rrIntervals(bpm: 70, beats: 7, seed: 9)
        let strip = SyntheticECG.strip(rrIntervals: rr)
        let detected = RPeakDetector.detectPeaks(in: strip.samples)

        let matched = strip.rPeaks.filter { known in
            detected.contains { abs($0 - known) <= tolerance }
        }
        let sensitivity = Double(matched.count) / Double(strip.rPeaks.count)
        XCTAssertGreaterThanOrEqual(
            sensitivity, 0.95,
            "matched \(matched.count) of \(strip.rPeaks.count) known beats; detected \(detected)"
        )
        XCTAssertLessThanOrEqual(
            detected.count, strip.rPeaks.count + 2,
            "too many detections (false positives): \(detected)"
        )
    }

    func testStreamingMatchesBatchProcessing() {
        let strip = SyntheticECG.strip(rrIntervals: SyntheticECG.rrIntervals(bpm: 75, beats: 12))
        let batch = RPeakDetector.detectPeaks(in: strip.samples)

        let detector = RPeakDetector()
        var streamed: [Int] = []
        for sample in strip.samples {
            if let peak = detector.process(sample) {
                streamed.append(peak)
            }
        }
        XCTAssertEqual(streamed, batch)
    }

    func testDetectedPeaksAreStrictlyIncreasingAndOutsideRefractory() {
        let strip = SyntheticECG.strip(rrIntervals: SyntheticECG.rrIntervals(bpm: 80, beats: 20))
        let detected = RPeakDetector.detectPeaks(in: strip.samples)
        XCTAssertFalse(detected.isEmpty)
        for (previous, next) in zip(detected, detected.dropFirst()) {
            XCTAssertGreaterThan(next - previous, 72, "peaks closer than the 200 ms refractory period")
        }
    }

    func testResetRestoresInitialState() {
        let strip = SyntheticECG.strip(rrIntervals: SyntheticECG.rrIntervals(bpm: 70, beats: 8))
        let detector = RPeakDetector()
        let first = detector.process(strip.samples)
        detector.reset()
        XCTAssertEqual(detector.sampleIndex, 0)
        let second = detector.process(strip.samples)
        XCTAssertEqual(first, second)
    }
}
