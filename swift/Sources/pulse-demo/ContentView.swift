import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var engine: DemoEngine

    var body: some View {
        VStack(spacing: 12) {
            header
            if engine.isBradycardiaActive {
                bradycardiaBanner
            }
            WaveformView()
            controls
        }
        .padding(16)
        .animation(.easeInOut(duration: 0.2), value: engine.isBradycardiaActive)
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 2) {
                Text("PulseKit").font(.title2.bold())
                Text(engine.statusMessage).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            HStack(spacing: 6) {
                Image(systemName: "heart.fill").foregroundStyle(.red)
                Text(heartRateText)
                    .font(.system(.title2, design: .rounded).bold().monospacedDigit())
                Text("bpm").font(.callout).foregroundStyle(.secondary)
            }
        }
    }

    private var bradycardiaBanner: some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
            Text("BRADYCARDIA — heart rate below 50 bpm for over 10 s").font(.callout.bold())
            Spacer()
        }
        .foregroundStyle(.white)
        .padding(.vertical, 8)
        .padding(.horizontal, 12)
        .background(Color.red, in: RoundedRectangle(cornerRadius: 8))
        .transition(.move(edge: .top).combined(with: .opacity))
    }

    private var controls: some View {
        HStack(spacing: 12) {
            Button {
                engine.togglePlayback()
            } label: {
                Image(systemName: engine.isPlaying ? "pause.fill" : "play.fill")
                    .frame(width: 24)
            }
            .keyboardShortcut(.space, modifiers: [])
            .help(engine.isPlaying ? "Pause" : "Play")

            Button {
                engine.restart()
            } label: {
                Image(systemName: "arrow.counterclockwise")
            }
            .help("Restart")

            Slider(value: $engine.speed, in: 0.5...4) {
                Text("Speed")
            } minimumValueLabel: {
                Text("0.5×").font(.caption)
            } maximumValueLabel: {
                Text("4×").font(.caption)
            }
            .frame(maxWidth: 280)
            Text(String(format: "%.1f×", engine.speed))
                .font(.callout.monospacedDigit())
                .frame(width: 40, alignment: .leading)

            Spacer()
            Text(elapsedText).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        }
    }

    private var heartRateText: String {
        engine.heartRate.map { String(Int($0.rounded())) } ?? "--"
    }

    private var elapsedText: String {
        guard let strip = engine.strip else { return "" }
        let elapsed = Double(engine.cursor) / strip.samplingRate
        return String(format: "%.1f / %.1f s", elapsed, strip.duration)
    }
}
