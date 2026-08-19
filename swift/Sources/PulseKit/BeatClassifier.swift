import CoreML
import Foundation

/// Runtime wrapper around the PulseNet Core ML model.
///
/// Loads the model from an `.mlpackage` (compiled on the fly with
/// `MLModel.compileModel(at:)`) or a pre-compiled `.mlmodelc` URL — no Xcode
/// code generation. On-the-fly compilation writes a temporary `.mlmodelc`
/// that lives for the process; long-lived apps should compile once and pass
/// the persisted `.mlmodelc` URL instead. Prediction is thread-safe: all
/// stored state is immutable and `MLModel` predictions are reentrant, hence
/// the `@unchecked Sendable`.
public final class BeatClassifier: @unchecked Sendable {
    /// Model input name, per the frozen contract: Float32, shape (1, 1, 360).
    public static let inputName = "ecg_window"
    /// Model output name, per the frozen contract: Float32, shape (1, 5).
    public static let outputName = "beat_logits"
    /// Samples per input window.
    public static let windowLength = ECGPreprocessor.windowLength

    public struct Prediction: Sendable {
        /// Raw logits in AAMI class order N, S, V, F, Q.
        public let logits: [Float]
        /// Softmax of `logits`.
        public let probabilities: [Float]
        /// Argmax class.
        public let beatClass: AAMIClass
        /// Probability of `beatClass`.
        public let confidence: Float
    }

    public enum ClassifierError: Error, Equatable {
        case invalidWindowLength(expected: Int, actual: Int)
        case unexpectedOutput(name: String)
    }

    private let model: MLModel

    /// Loads a model from an `.mlpackage` or compiled `.mlmodelc` URL.
    public init(contentsOf url: URL, computeUnits: MLComputeUnits = .all) async throws {
        let compiledURL: URL
        if url.pathExtension == "mlmodelc" {
            compiledURL = url
        } else {
            compiledURL = try await MLModel.compileModel(at: url)
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        model = try MLModel(contentsOf: compiledURL, configuration: configuration)
    }

    /// Classifies one z-normalized 360-sample window (see
    /// `ECGPreprocessor.normalizedWindow(in:centeredOn:length:)`).
    public func classify(_ window: [Float]) throws -> Prediction {
        guard window.count == Self.windowLength else {
            throw ClassifierError.invalidWindowLength(expected: Self.windowLength, actual: window.count)
        }
        let input = try MLMultiArray(
            shape: [1, 1, NSNumber(value: Self.windowLength)],
            dataType: .float32
        )
        input.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
            _ = buffer.update(fromContentsOf: window)
        }
        let features = try MLDictionaryFeatureProvider(
            dictionary: [Self.inputName: MLFeatureValue(multiArray: input)]
        )
        let output = try model.prediction(from: features)
        guard let logitsArray = output.featureValue(for: Self.outputName)?.multiArrayValue,
              logitsArray.count == AAMIClass.allCases.count else {
            throw ClassifierError.unexpectedOutput(name: Self.outputName)
        }
        let logits = (0..<logitsArray.count).map { logitsArray[$0].floatValue }
        let probabilities = softmax(logits)
        let best = probabilities.indices.max { probabilities[$0] < probabilities[$1] }!
        return Prediction(
            logits: logits,
            probabilities: probabilities,
            beatClass: AAMIClass(rawValue: best)!,
            confidence: probabilities[best]
        )
    }

    private func softmax(_ values: [Float]) -> [Float] {
        let maxValue = values.max() ?? 0
        let exponentials = values.map { expf($0 - maxValue) }
        let total = exponentials.reduce(0, +)
        return exponentials.map { $0 / total }
    }
}
