import PulseKit
import SwiftUI

/// Monitor-style scrolling ECG trace with per-beat class chips, drawn with
/// `Canvas`.
struct WaveformView: View {
    @EnvironmentObject private var engine: DemoEngine

    private let visibleSeconds = 6.0
    private let millivoltRange: ClosedRange<CGFloat> = -0.7...1.7
    private let chipSize = CGSize(width: 22, height: 18)

    var body: some View {
        Canvas { context, size in
            drawGrid(in: &context, size: size)
            guard let strip = engine.strip, engine.cursor > 1 else { return }

            let visibleCount = Int(visibleSeconds * strip.samplingRate)
            let end = engine.cursor
            let start = max(0, end - visibleCount)
            func x(_ sampleIndex: Int) -> CGFloat {
                CGFloat(sampleIndex - start) / CGFloat(visibleCount) * size.width
            }
            func y(_ millivolts: Float) -> CGFloat {
                let unit = (millivoltRange.upperBound - CGFloat(millivolts))
                    / (millivoltRange.upperBound - millivoltRange.lowerBound)
                return unit * size.height
            }

            var trace = Path()
            trace.move(to: CGPoint(x: x(start), y: y(strip.samples[start])))
            for i in (start + 1)..<end {
                trace.addLine(to: CGPoint(x: x(i), y: y(strip.samples[i])))
            }
            context.stroke(trace, with: .color(.green), lineWidth: 1.5)

            for beat in engine.beats where beat.id >= start && beat.id < end {
                drawChip(for: beat, at: x(beat.id), in: &context, size: size)
            }
        }
        .background(Color.black.opacity(0.88), in: RoundedRectangle(cornerRadius: 12))
        .frame(minHeight: 260)
    }

    private func drawGrid(in context: inout GraphicsContext, size: CGSize) {
        var grid = Path()
        for second in 0...Int(visibleSeconds) {
            let x = CGFloat(second) / visibleSeconds * size.width
            grid.move(to: CGPoint(x: x, y: 0))
            grid.addLine(to: CGPoint(x: x, y: size.height))
        }
        let span = millivoltRange.upperBound - millivoltRange.lowerBound
        let firstLine = (millivoltRange.lowerBound * 2).rounded(.up) / 2 // 0.5 mV multiples
        for step in stride(from: firstLine, through: millivoltRange.upperBound, by: 0.5) {
            let y = (millivoltRange.upperBound - step) / span * size.height
            grid.move(to: CGPoint(x: 0, y: y))
            grid.addLine(to: CGPoint(x: size.width, y: y))
        }
        context.stroke(grid, with: .color(.green.opacity(0.12)), lineWidth: 1)
    }

    private func drawChip(for beat: DetectedBeat, at x: CGFloat, in context: inout GraphicsContext, size: CGSize) {
        var marker = Path()
        marker.move(to: CGPoint(x: x, y: chipSize.height + 6))
        marker.addLine(to: CGPoint(x: x, y: size.height))
        context.stroke(marker, with: .color(.white.opacity(0.12)), lineWidth: 1)

        let rect = CGRect(
            x: min(max(0, x - chipSize.width / 2), size.width - chipSize.width),
            y: 4,
            width: chipSize.width,
            height: chipSize.height
        )
        context.fill(
            Path(roundedRect: rect, cornerRadius: 5),
            with: .color(beat.beatClass?.chipColor ?? .gray)
        )
        context.draw(
            Text(beat.beatClass?.label ?? "R").font(.system(size: 11, weight: .bold)).foregroundColor(.white),
            at: CGPoint(x: rect.midX, y: rect.midY)
        )
    }
}

extension AAMIClass {
    var chipColor: Color {
        switch self {
        case .normal: .green
        case .supraventricular: .orange
        case .ventricular: .red
        case .fusion: .purple
        case .unknown: .gray
        }
    }
}
