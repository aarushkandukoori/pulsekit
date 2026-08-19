import Foundation

/// Deterministic synthetic single-lead ECG for tests: repeating PQRST
/// morphology built from Gaussians, with configurable RR intervals, slight
/// beat-to-beat amplitude jitter, baseline wander, and noise. Mirrors the
/// generator used for the bundled demo strip.
enum SyntheticECG {
    struct Strip {
        let samples: [Float]
        let rPeaks: [Int]
        let samplingRate: Double
    }

    /// Builds a strip from explicit RR intervals (seconds), starting with a
    /// beat at `firstBeatTime`.
    static func strip(
        rrIntervals: [Double],
        firstBeatTime: Double = 0.5,
        samplingRate: Double = 360,
        tailSeconds: Double = 0.5,
        noiseAmplitude: Float = 0.008,
        seed: UInt64 = 20_260_819
    ) -> Strip {
        var beatTimes = [firstBeatTime]
        for rr in rrIntervals {
            beatTimes.append(beatTimes.last! + rr)
        }
        let duration = beatTimes.last! + tailSeconds
        let count = Int(duration * samplingRate)
        var rng = SplitMix64(seed: seed)

        var samples = [Float](repeating: 0, count: count)
        for beat in beatTimes {
            let amplitude = 1.1 * (1.0 + 0.05 * rng.nextGaussian())
            addGaussian(&samples, center: beat - 0.200, sigma: 0.028, amplitude: 0.12, rate: samplingRate)  // P
            addGaussian(&samples, center: beat - 0.028, sigma: 0.009, amplitude: -0.12, rate: samplingRate) // Q
            addGaussian(&samples, center: beat, sigma: 0.012, amplitude: amplitude, rate: samplingRate)     // R
            addGaussian(&samples, center: beat + 0.030, sigma: 0.010, amplitude: -0.20, rate: samplingRate) // S
            addGaussian(&samples, center: beat + 0.300, sigma: 0.055, amplitude: 0.30, rate: samplingRate)  // T
        }
        for i in samples.indices {
            let t = Double(i) / samplingRate
            samples[i] += Float(0.05 * sin(2 * .pi * 0.25 * t + 1.0))
            samples[i] += noiseAmplitude * rng.nextGaussian()
        }
        let rPeaks = beatTimes.map { Int(($0 * samplingRate).rounded()) }
        return Strip(samples: samples, rPeaks: rPeaks, samplingRate: samplingRate)
    }

    /// RR intervals for a constant heart rate with a small deterministic jitter.
    static func rrIntervals(bpm: Double, beats: Int, jitter: Double = 0.02, seed: UInt64 = 7) -> [Double] {
        var rng = SplitMix64(seed: seed)
        return (0..<beats).map { _ in
            let noise: Double = jitter * Double(rng.nextGaussian())
            return (60 / bpm) * (1 + noise)
        }
    }

    private static func addGaussian(
        _ samples: inout [Float],
        center: Double,
        sigma: Double,
        amplitude: Float,
        rate: Double
    ) {
        let halfWidth = Int((5 * sigma * rate).rounded(.up))
        let centerIndex = Int((center * rate).rounded())
        let low = max(0, centerIndex - halfWidth)
        let high = min(samples.count - 1, centerIndex + halfWidth)
        guard low <= high else { return }
        for i in low...high {
            let t = Double(i) / rate - center
            samples[i] += amplitude * Float(exp(-0.5 * (t / sigma) * (t / sigma)))
        }
    }
}

/// Deterministic 64-bit PRNG (SplitMix64) so tests are reproducible across
/// platforms and runs.
struct SplitMix64: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        state = seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// Standard normal via Box–Muller.
    mutating func nextGaussian() -> Float {
        let u1 = Double(next() >> 11) / Double(1 << 53)
        let u2 = Double(next() >> 11) / Double(1 << 53)
        return Float((-2 * log(max(u1, .leastNormalMagnitude))).squareRoot() * cos(2 * .pi * u2))
    }
}
