import XCTest
@testable import PulseKit

final class RRMonitorTests: XCTestCase {
    func testBradycardiaFiresOnSustainedSlowRhythm() {
        var monitor = RRMonitor()
        var events: [RRMonitor.Event] = []

        // 40 bpm: RR = 1.5 s. The slow region starts at the first beat (t = 0),
        // so the alert must fire at the first beat with t - 0 >= 10, i.e. t = 10.5.
        var firedAt: TimeInterval?
        for i in 0...10 {
            let t = TimeInterval(i) * 1.5
            if let event = monitor.addBeat(at: t) {
                events.append(event)
                if event == .bradycardiaStarted { firedAt = t }
            }
        }
        XCTAssertEqual(events, [.bradycardiaStarted])
        XCTAssertEqual(firedAt, 10.5)
        XCTAssertTrue(monitor.isBradycardiaActive)
        XCTAssertEqual(monitor.heartRate ?? 0, 40, accuracy: 0.01)
    }

    func testSilentOnNormalRhythm() {
        var monitor = RRMonitor()
        // 75 bpm for one minute.
        for i in 0..<75 {
            XCTAssertNil(monitor.addBeat(at: TimeInterval(i) * 0.8))
        }
        XCTAssertFalse(monitor.isBradycardiaActive)
        XCTAssertEqual(monitor.heartRate ?? 0, 75, accuracy: 0.01)
    }

    func testBriefSlowSpellDoesNotFire() {
        var monitor = RRMonitor()
        var time: TimeInterval = 0
        // 6 s below threshold (short of the 10 s sustain), then normal rhythm.
        var events: [RRMonitor.Event] = []
        for rr in [1.5, 1.5, 1.5, 1.5] + Array(repeating: 0.8, count: 20) {
            time += rr
            if let event = monitor.addBeat(at: time) { events.append(event) }
        }
        XCTAssertEqual(events, [])
        XCTAssertFalse(monitor.isBradycardiaActive)
    }

    func testRecoveryEmitsBradycardiaEnded() {
        var monitor = RRMonitor()
        var events: [RRMonitor.Event] = []
        var time: TimeInterval = 0
        for rr in Array(repeating: 1.5, count: 8) + Array(repeating: 0.8, count: 3) {
            time += rr
            if let event = monitor.addBeat(at: time) { events.append(event) }
        }
        XCTAssertEqual(events, [.bradycardiaStarted, .bradycardiaEnded])
        XCTAssertFalse(monitor.isBradycardiaActive)
    }

    func testHeartRateUsesRollingWindow() {
        var monitor = RRMonitor(rollingWindowBeats: 4)
        var time: TimeInterval = 0
        // Eight slow intervals followed by four fast ones: the rolling mean
        // must reflect only the last four (RR = 0.5 s -> 120 bpm).
        for rr in Array(repeating: 1.0, count: 8) + Array(repeating: 0.5, count: 4) {
            time += rr
            monitor.addBeat(at: time)
        }
        XCTAssertEqual(monitor.heartRate ?? 0, 120, accuracy: 0.01)
    }

    func testSampleIndexConvenienceMatchesTimeAPI() {
        var bySample = RRMonitor()
        var byTime = RRMonitor()
        for beat in [180, 468, 756] {
            bySample.addBeat(atSample: beat, samplingRate: 360)
            byTime.addBeat(at: TimeInterval(beat) / 360)
        }
        XCTAssertEqual(bySample.heartRate, byTime.heartRate)
    }
}
