import XCTest
@testable import PulseKit

final class BeatClassifierTests: XCTestCase {
    /// `<repo>/models/PulseNet.mlpackage`, resolved relative to this file so the
    /// test needs no environment configuration.
    private static let modelURL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent() // PulseKitTests
        .deletingLastPathComponent() // Tests
        .deletingLastPathComponent() // swift
        .deletingLastPathComponent() // repo root
        .appendingPathComponent("models/PulseNet.mlpackage")

    private func loadClassifier() async throws -> BeatClassifier {
        guard FileManager.default.fileExists(atPath: Self.modelURL.path) else {
            throw XCTSkip("models/PulseNet.mlpackage not present; run the conversion pipeline first")
        }
        return try await BeatClassifier(contentsOf: Self.modelURL)
    }

    func testClassifiesNormalizedWindow() async throws {
        let classifier = try await loadClassifier()
        let strip = SyntheticECG.strip(rrIntervals: [0.8, 0.8])
        let window = ECGPreprocessor.normalizedWindow(in: strip.samples, centeredOn: strip.rPeaks[1])

        let prediction = try classifier.classify(window)
        XCTAssertEqual(prediction.logits.count, 5)
        XCTAssertEqual(prediction.probabilities.count, 5)
        XCTAssertEqual(prediction.probabilities.reduce(0, +), 1, accuracy: 1e-4)
        XCTAssertEqual(prediction.confidence, prediction.probabilities.max())
        XCTAssertEqual(prediction.beatClass.rawValue,
                       prediction.logits.indices.max { prediction.logits[$0] < prediction.logits[$1] })
    }

    func testPredictionsAreDeterministic() async throws {
        let classifier = try await loadClassifier()
        let strip = SyntheticECG.strip(rrIntervals: [0.8, 0.8])
        let window = ECGPreprocessor.normalizedWindow(in: strip.samples, centeredOn: strip.rPeaks[1])
        let first = try classifier.classify(window)
        let second = try classifier.classify(window)
        XCTAssertEqual(first.logits, second.logits)
    }

    func testRejectsWrongWindowLength() async throws {
        let classifier = try await loadClassifier()
        XCTAssertThrowsError(try classifier.classify([Float](repeating: 0, count: 100))) { error in
            XCTAssertEqual(
                error as? BeatClassifier.ClassifierError,
                .invalidWindowLength(expected: 360, actual: 100)
            )
        }
    }
}
