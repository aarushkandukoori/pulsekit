import CoreML
import Foundation
import PulseKit

/// Single-window prediction latency benchmark for a PulseNet model.
///
///     pulse-bench <model.mlpackage | model.mlmodelc> [runs]
///
/// Times `runs` predictions (default 1000) after 100 warmup runs and prints
/// the median and p99 latency — the Swift-side numbers quoted in the README.
@main
struct Benchmark {
    static let warmupRuns = 100
    static let defaultRuns = 1000

    static func main() async {
        let arguments = CommandLine.arguments
        guard arguments.count >= 2 && arguments.count <= 3 else {
            FileHandle.standardError.write(Data(
                "usage: pulse-bench <model.mlpackage | model.mlmodelc> [runs]\n".utf8
            ))
            exit(64)
        }
        let modelURL = URL(fileURLWithPath: arguments[1])
        var runs = defaultRuns
        if arguments.count == 3 {
            guard let parsed = Int(arguments[2]), parsed > 0 else {
                FileHandle.standardError.write(Data("pulse-bench: runs must be a positive integer\n".utf8))
                exit(64)
            }
            runs = parsed
        }

        do {
            let classifier = try await BeatClassifier(contentsOf: modelURL)
            let window = ECGPreprocessor.zNormalized(syntheticBeatWindow())
            let clock = ContinuousClock()

            for _ in 0..<warmupRuns {
                _ = try classifier.classify(window)
            }
            var latencies: [Double] = []
            latencies.reserveCapacity(runs)
            for _ in 0..<runs {
                let elapsed = try clock.measure { _ = try classifier.classify(window) }
                latencies.append(elapsed.milliseconds)
            }
            latencies.sort()

            print("model:  \(modelURL.lastPathComponent)")
            print("runs:   \(runs) (after \(warmupRuns) warmup)")
            print(String(format: "median: %.3f ms", percentile(latencies, 50)))
            print(String(format: "p99:    %.3f ms", percentile(latencies, 99)))
        } catch {
            FileHandle.standardError.write(Data("pulse-bench: \(error)\n".utf8))
            exit(1)
        }
    }

    /// One idealized PQRST beat, 360 samples centered on the R-peak.
    static func syntheticBeatWindow() -> [Float] {
        let rate = 360.0
        let waves: [(offset: Double, sigma: Double, amplitude: Float)] = [
            (-0.200, 0.028, 0.12),  // P
            (-0.028, 0.009, -0.12), // Q
            (0.000, 0.012, 1.10),   // R
            (0.030, 0.010, -0.20),  // S
            (0.300, 0.055, 0.30),   // T
        ]
        return (0..<ECGPreprocessor.windowLength).map { i in
            let t = Double(i - ECGPreprocessor.windowLength / 2) / rate
            return waves.reduce(Float(0)) { sum, wave in
                let z = (t - wave.offset) / wave.sigma
                return sum + wave.amplitude * Float(exp(-0.5 * z * z))
            }
        }
    }

    /// Nearest-rank percentile of an ascending-sorted array.
    static func percentile(_ sorted: [Double], _ p: Double) -> Double {
        precondition(!sorted.isEmpty)
        let rank = Int((p / 100 * Double(sorted.count)).rounded(.up))
        return sorted[min(max(rank, 1), sorted.count) - 1]
    }
}

private extension Duration {
    var milliseconds: Double {
        let (seconds, attoseconds) = components
        return Double(seconds) * 1_000 + Double(attoseconds) * 1e-15
    }
}
