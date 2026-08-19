import Foundation

/// Window extraction and normalization mirroring the Python training pipeline.
///
/// The model contract expects a 360-sample (1.0 s at 360 Hz) window centered on
/// the R-peak, z-normalized per window. Both operations must match the training
/// code bit-for-bit in spirit: population standard deviation (ddof = 0), an
/// epsilon of 1e-8 in the denominator, and NumPy-style `reflect` padding
/// (boundary sample not repeated) at the signal edges.
public enum ECGPreprocessor {
    /// Samples per model window (1.0 s at 360 Hz).
    public static let windowLength = 360

    /// Added to the standard deviation before dividing, as in training.
    public static let normalizationEpsilon: Float = 1e-8

    /// Z-normalizes a window: subtract the mean, divide by (population std + 1e-8).
    public static func zNormalized(_ samples: [Float]) -> [Float] {
        guard !samples.isEmpty else { return samples }
        let n = Double(samples.count)
        let mean = samples.reduce(0.0) { $0 + Double($1) } / n
        let variance = samples.reduce(0.0) { $0 + (Double($1) - mean) * (Double($1) - mean) } / n
        let scale = Float(1.0 / (variance.squareRoot() + Double(normalizationEpsilon)))
        let center = Float(mean)
        return samples.map { ($0 - center) * scale }
    }

    /// Extracts a `length`-sample window centered on `rPeak`.
    ///
    /// The window covers indices `rPeak - length/2 ..< rPeak + length - length/2`,
    /// so for the default length of 360 the R-peak lands at window index 180 —
    /// identical to `signal[r - 180 : r + 180]` in the training code. Indices
    /// outside the signal are reflected without repeating the edge sample
    /// (NumPy `mode="reflect"`).
    public static func window(
        in signal: [Float],
        centeredOn rPeak: Int,
        length: Int = windowLength
    ) -> [Float] {
        precondition(!signal.isEmpty, "cannot extract a window from an empty signal")
        precondition(length > 0, "window length must be positive")
        let start = rPeak - length / 2
        return (start..<(start + length)).map { signal[reflectedIndex($0, count: signal.count)] }
    }

    /// `window(in:centeredOn:length:)` followed by `zNormalized(_:)` — the exact
    /// input the model expects for a beat at `rPeak`.
    public static func normalizedWindow(
        in signal: [Float],
        centeredOn rPeak: Int,
        length: Int = windowLength
    ) -> [Float] {
        zNormalized(window(in: signal, centeredOn: rPeak, length: length))
    }

    /// Maps an out-of-range index into `0..<count` by mirroring about the ends
    /// without repeating the boundary sample: for a 4-sample signal, index -1
    /// maps to 1 and index 4 maps to 2.
    static func reflectedIndex(_ index: Int, count: Int) -> Int {
        if index >= 0 && index < count { return index }
        guard count > 1 else { return 0 }
        let period = 2 * (count - 1)
        let phase = ((index % period) + period) % period
        return phase < count ? phase : period - phase
    }
}
