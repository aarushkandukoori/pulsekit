import Foundation
import PulseKit
import SwiftUI

/// A beat found during replay. `beatClass` is nil while classification is
/// pending, and stays nil in detector-only mode.
struct DetectedBeat: Identifiable {
    let id: Int // R-peak sample index
    var beatClass: AAMIClass?
}

/// Replays the bundled strip through the PulseKit pipeline in signal time
/// (scaled by `speed`): every sample goes through `RPeakDetector`, every
/// detected beat through `RRMonitor` and — when a model is configured —
/// `BeatClassifier`.
@MainActor
final class DemoEngine: ObservableObject {
    @Published private(set) var strip: DemoStrip?
    /// Samples replayed so far; the waveform is drawn up to this index.
    @Published private(set) var cursor = 0
    @Published private(set) var beats: [DetectedBeat] = []
    @Published private(set) var heartRate: Double?
    @Published private(set) var isBradycardiaActive = false
    @Published private(set) var isPlaying = false
    @Published private(set) var statusMessage = "Loading…"
    /// Replay speed multiplier (1 = real time).
    @Published var speed = 1.0

    private let detector = RPeakDetector()
    private var monitor = RRMonitor()
    private var classifier: BeatClassifier?
    private var playbackTask: Task<Void, Never>?
    private var sampleRemainder = 0.0

    /// Loads the bundled strip and, if configured, the Core ML model, then
    /// starts playback.
    func start() async {
        do {
            strip = try DemoStrip.loadBundled()
        } catch {
            statusMessage = "Failed to load demo strip: \(error.localizedDescription)"
            return
        }
        if let url = Self.configuredModelURL() {
            do {
                classifier = try await BeatClassifier(contentsOf: url)
                statusMessage = "Classifier: \(url.lastPathComponent)"
            } catch {
                statusMessage = "Model load failed (\(error.localizedDescription)) — detector-only mode"
            }
        } else {
            statusMessage = "Detector-only mode — pass a .mlpackage path to classify beats"
        }
        play()
    }

    func play() {
        guard !isPlaying, let strip, cursor < strip.samples.count else { return }
        isPlaying = true
        playbackTask = Task { [weak self] in
            var lastTick = ContinuousClock.now
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(16))
                let now = ContinuousClock.now
                guard let self, self.isPlaying else { return }
                self.advance(bySeconds: lastTick.duration(to: now).seconds * self.speed)
                lastTick = now
            }
        }
    }

    func pause() {
        isPlaying = false
        playbackTask?.cancel()
        playbackTask = nil
    }

    func togglePlayback() {
        isPlaying ? pause() : play()
    }

    func restart() {
        pause()
        detector.reset()
        monitor.reset()
        beats = []
        heartRate = nil
        isBradycardiaActive = false
        cursor = 0
        sampleRemainder = 0
        play()
    }

    // MARK: - Replay

    private func advance(bySeconds elapsed: Double) {
        guard let strip else { return }
        sampleRemainder += elapsed * strip.samplingRate
        // Drop any backlog beyond 4 s (e.g. after the process was suspended)
        // rather than fast-forwarding through it.
        sampleRemainder = min(sampleRemainder, 4 * strip.samplingRate)
        let toProcess = Int(sampleRemainder)
        sampleRemainder -= Double(toProcess)
        guard toProcess > 0 else { return }

        var index = cursor
        for _ in 0..<toProcess {
            guard index < strip.samples.count else { break }
            if let rPeak = detector.process(strip.samples[index]) {
                handleBeat(at: rPeak, in: strip)
            }
            index += 1
        }
        cursor = index
        if index == strip.samples.count {
            pause()
        }
    }

    private func handleBeat(at rPeak: Int, in strip: DemoStrip) {
        monitor.addBeat(atSample: rPeak, samplingRate: strip.samplingRate)
        heartRate = monitor.heartRate
        isBradycardiaActive = monitor.isBradycardiaActive
        beats.append(DetectedBeat(id: rPeak, beatClass: nil))

        guard let classifier else { return }
        // Replay owns the whole strip, so the window may extend past the
        // cursor; a live pipeline would buffer half a window instead.
        let samples = strip.samples
        Task.detached { [weak self] in
            let window = ECGPreprocessor.normalizedWindow(in: samples, centeredOn: rPeak)
            guard let prediction = try? classifier.classify(window) else { return }
            await self?.setClass(prediction.beatClass, forBeatAt: rPeak)
        }
    }

    private func setClass(_ beatClass: AAMIClass, forBeatAt rPeak: Int) {
        guard let index = beats.firstIndex(where: { $0.id == rPeak }) else { return }
        beats[index].beatClass = beatClass
    }

    /// Model path from the first positional CLI argument, or the `modelPath`
    /// user default (`pulse-demo -modelPath /path/to/PulseNet.mlpackage`).
    /// Tokens following a `-flag` are that flag's value (e.g. Xcode's
    /// `-NSDocumentRevisionsDebugMode YES`), not a model path.
    private static func configuredModelURL() -> URL? {
        let arguments = CommandLine.arguments.dropFirst()
        var skipNext = false
        for argument in arguments {
            if skipNext {
                skipNext = false
            } else if argument.hasPrefix("-") {
                skipNext = true
            } else {
                return URL(fileURLWithPath: argument)
            }
        }
        if let path = UserDefaults.standard.string(forKey: "modelPath") {
            return URL(fileURLWithPath: path)
        }
        return nil
    }
}

extension Duration {
    var seconds: Double {
        let (seconds, attoseconds) = components
        return Double(seconds) + Double(attoseconds) * 1e-18
    }
}
