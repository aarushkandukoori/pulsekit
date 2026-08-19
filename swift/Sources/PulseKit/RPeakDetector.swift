import Foundation

/// Streaming Pan-Tompkins-style QRS detector. Pure Swift, no dependencies.
///
/// Per-sample pipeline: short moving-average low-pass → five-point difference
/// filter (band-pass approximation that emphasizes QRS slopes) → squaring →
/// 150 ms moving-window integration → adaptive two-level threshold with a
/// 200 ms refractory period. Each accepted integration peak is refined to an
/// R-peak index by locating the maximum of the low-passed signal over the
/// preceding ~180 ms.
///
/// Thresholds adapt to the signal, so detection is amplitude-scale free. The
/// first second is a learning phase that seeds the thresholds; no peaks are
/// reported during it. Simplifications vs. the original algorithm: no RR-based
/// search-back for missed beats and no T-wave slope discrimination. A
/// predominantly positive R deflection (e.g. lead MLII) is assumed.
public final class RPeakDetector {
    public let samplingRate: Double

    // Window sizes in samples.
    private let lowPassWidth: Int
    private let integrationWidth: Int
    private let refractoryLength: Int
    private let searchBackLength: Int
    private let learningLength: Int
    private let lowPassDelay: Int

    private var lowPass: MovingAverage
    private var integrator: MovingAverage
    private var lowPassHistory: History

    // Adaptive threshold state, in units of the integrated signal.
    private var signalLevel: Float = 0
    private var noiseLevel: Float = 0
    private var learningMax: Float = 0
    private var learningSum: Float = 0

    // Local-maximum tracking on the integrated signal.
    private var previousIntegrated: Float = 0
    private var rising = false
    private var lastAcceptedPeakIndex = Int.min / 2
    private var lastRPeakIndex = Int.min / 2

    /// Number of samples consumed so far (== index of the next sample).
    public private(set) var sampleIndex = 0

    public init(samplingRate: Double = 360) {
        precondition(samplingRate > 0, "sampling rate must be positive")
        self.samplingRate = samplingRate
        lowPassWidth = max(2, Int(samplingRate * 0.014))       // ~14 ms smoothing
        integrationWidth = max(2, Int(samplingRate * 0.150))   // ~150 ms energy window
        refractoryLength = Int(samplingRate * 0.200)           // ~200 ms
        searchBackLength = integrationWidth + lowPassWidth + 8 // covers filter delays
        learningLength = Int(samplingRate)                     // 1 s threshold learning
        lowPassDelay = (lowPassWidth - 1) / 2
        lowPass = MovingAverage(width: lowPassWidth)
        integrator = MovingAverage(width: integrationWidth)
        lowPassHistory = History(capacity: searchBackLength + 8)
    }

    /// Feeds one sample; returns the index of a newly confirmed R-peak, if any.
    ///
    /// Detection is causal: a peak is reported ~100–180 ms after it occurs.
    @discardableResult
    public func process(_ sample: Float) -> Int? {
        let n = sampleIndex
        sampleIndex += 1

        lowPass.push(sample)
        let smoothed = lowPass.average
        lowPassHistory.store(smoothed, at: n)

        // Five-point difference filter (Pan–Tompkins derivative).
        let derivative: Float
        if n >= 4 {
            derivative = (2 * smoothed + lowPassHistory.value(at: n - 1)
                - lowPassHistory.value(at: n - 3) - 2 * lowPassHistory.value(at: n - 4)) / 8
        } else {
            derivative = 0
        }

        integrator.push(derivative * derivative)
        let integrated = integrator.average

        if n < learningLength {
            learningMax = max(learningMax, integrated)
            learningSum += integrated
            if n == learningLength - 1 {
                signalLevel = 0.5 * learningMax
                noiseLevel = 0.5 * learningSum / Float(learningLength)
            }
            _ = updateLocalMaximumState(integrated, at: n, reportPeaks: false)
            return nil
        }
        return updateLocalMaximumState(integrated, at: n, reportPeaks: true)
    }

    /// Feeds a batch of samples; returns all newly confirmed R-peak indices.
    @discardableResult
    public func process(_ samples: some Sequence<Float>) -> [Int] {
        samples.compactMap { process($0) }
    }

    /// Runs a fresh detector over an entire signal.
    public static func detectPeaks(in signal: [Float], samplingRate: Double = 360) -> [Int] {
        RPeakDetector(samplingRate: samplingRate).process(signal)
    }

    /// Restores the detector to its initial state.
    public func reset() {
        lowPass = MovingAverage(width: lowPassWidth)
        integrator = MovingAverage(width: integrationWidth)
        lowPassHistory = History(capacity: searchBackLength + 8)
        signalLevel = 0
        noiseLevel = 0
        learningMax = 0
        learningSum = 0
        previousIntegrated = 0
        rising = false
        lastAcceptedPeakIndex = Int.min / 2
        lastRPeakIndex = Int.min / 2
        sampleIndex = 0
    }

    // MARK: - Internals

    private func updateLocalMaximumState(_ integrated: Float, at n: Int, reportPeaks: Bool) -> Int? {
        defer { previousIntegrated = integrated }
        if integrated > previousIntegrated {
            rising = true
            return nil
        }
        guard integrated < previousIntegrated else { return nil }
        let wasRising = rising
        rising = false
        guard wasRising, reportPeaks else { return nil }
        return handleIntegrationPeak(at: n - 1, height: previousIntegrated)
    }

    private func handleIntegrationPeak(at peakIndex: Int, height: Float) -> Int? {
        // Ripples on the tail of an accepted QRS burst: ignore entirely.
        guard peakIndex - lastAcceptedPeakIndex > refractoryLength else { return nil }

        let threshold = noiseLevel + 0.25 * (signalLevel - noiseLevel)
        guard height > threshold else {
            noiseLevel = 0.125 * height + 0.875 * noiseLevel
            return nil
        }
        signalLevel = 0.125 * height + 0.875 * signalLevel
        lastAcceptedPeakIndex = peakIndex

        // The integration peak trails the R-peak by the filter delays plus up
        // to one integration window; the R-peak is the low-passed maximum in
        // that span (constant baseline offsets cannot change the argmax).
        let low = max(0, peakIndex - searchBackLength)
        var bestIndex = low
        var bestValue = -Float.infinity
        for i in low...peakIndex {
            let value = lowPassHistory.value(at: i)
            if value > bestValue {
                bestValue = value
                bestIndex = i
            }
        }
        let rPeak = max(0, bestIndex - lowPassDelay) // undo low-pass group delay
        guard rPeak - lastRPeakIndex > refractoryLength else { return nil }
        lastRPeakIndex = rPeak
        return rPeak
    }
}

/// Fixed-width moving average backed by a ring buffer and a running sum.
private struct MovingAverage {
    private var buffer: [Float]
    private var index = 0
    private var filled = 0
    private var sum: Float = 0

    init(width: Int) {
        buffer = Array(repeating: 0, count: width)
    }

    mutating func push(_ value: Float) {
        sum += value - buffer[index]
        buffer[index] = value
        index = (index + 1) % buffer.count
        if filled < buffer.count { filled += 1 }
    }

    var average: Float {
        filled > 0 ? sum / Float(filled) : 0
    }
}

/// Ring buffer addressed by absolute sample index; valid for the most recent
/// `capacity` samples.
private struct History {
    private var buffer: [Float]

    init(capacity: Int) {
        buffer = Array(repeating: 0, count: capacity)
    }

    mutating func store(_ value: Float, at index: Int) {
        buffer[index % buffer.count] = value
    }

    func value(at index: Int) -> Float {
        buffer[index % buffer.count]
    }
}
