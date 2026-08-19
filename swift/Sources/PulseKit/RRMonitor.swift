import Foundation

/// Rolling heart-rate estimation and sustained-bradycardia alerting from
/// R-peak times.
///
/// Heart rate is the mean over a rolling window of recent RR intervals.
/// A bradycardia alert fires when the instantaneous rate stays below the
/// threshold (default 50 bpm) for at least the sustain duration (default
/// 10 s), mirroring BUMP's alert semantics; it clears on the first interval
/// back at or above the threshold.
public struct RRMonitor: Sendable {
    public enum Event: Equatable, Sendable {
        case bradycardiaStarted
        case bradycardiaEnded
    }

    /// Alert threshold in beats per minute.
    public let bradycardiaThreshold: Double
    /// How long the rate must stay below threshold before the alert fires.
    public let sustainDuration: TimeInterval
    /// Number of RR intervals averaged for `heartRate`.
    public let rollingWindowBeats: Int

    /// Rolling mean heart rate in bpm; nil until two beats have been seen.
    public private(set) var heartRate: Double?
    /// True while a bradycardia alert is active.
    public private(set) var isBradycardiaActive = false

    private var lastBeatTime: TimeInterval?
    private var intervals: [TimeInterval] = []
    private var slowSince: TimeInterval?

    public init(
        bradycardiaThresholdBPM: Double = 50,
        sustainDuration: TimeInterval = 10,
        rollingWindowBeats: Int = 8
    ) {
        precondition(bradycardiaThresholdBPM > 0, "threshold must be positive")
        precondition(sustainDuration > 0, "sustain duration must be positive")
        precondition(rollingWindowBeats > 0, "rolling window must be positive")
        bradycardiaThreshold = bradycardiaThresholdBPM
        self.sustainDuration = sustainDuration
        self.rollingWindowBeats = rollingWindowBeats
    }

    /// Records a beat at `time` (seconds, monotonically increasing) and returns
    /// a state-transition event, if one occurred. Non-increasing times are
    /// ignored.
    @discardableResult
    public mutating func addBeat(at time: TimeInterval) -> Event? {
        guard let previous = lastBeatTime else {
            lastBeatTime = time
            return nil
        }
        let rr = time - previous
        guard rr > 0 else { return nil }
        lastBeatTime = time

        intervals.append(rr)
        if intervals.count > rollingWindowBeats {
            intervals.removeFirst(intervals.count - rollingWindowBeats)
        }
        heartRate = 60 * Double(intervals.count) / intervals.reduce(0, +)

        let instantaneousRate = 60 / rr
        if instantaneousRate < bradycardiaThreshold {
            let start = slowSince ?? previous
            slowSince = start
            if time - start >= sustainDuration && !isBradycardiaActive {
                isBradycardiaActive = true
                return .bradycardiaStarted
            }
        } else {
            slowSince = nil
            if isBradycardiaActive {
                isBradycardiaActive = false
                return .bradycardiaEnded
            }
        }
        return nil
    }

    /// Convenience for sample-indexed beats: `time = sampleIndex / samplingRate`.
    @discardableResult
    public mutating func addBeat(atSample sampleIndex: Int, samplingRate: Double) -> Event? {
        addBeat(at: TimeInterval(sampleIndex) / samplingRate)
    }

    /// Restores the monitor to its initial state.
    public mutating func reset() {
        heartRate = nil
        isBradycardiaActive = false
        lastBeatTime = nil
        intervals.removeAll()
        slowSince = nil
    }
}
