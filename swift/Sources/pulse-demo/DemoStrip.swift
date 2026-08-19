import Foundation

/// The bundled demo ECG strip: CSV with header `sample_index,mv`, one sample
/// per row, recorded/synthesized at 360 Hz.
struct DemoStrip {
    let samples: [Float]
    let samplingRate: Double

    var duration: TimeInterval { Double(samples.count) / samplingRate }

    static func loadBundled() throws -> DemoStrip {
        guard let url = Bundle.module.url(forResource: "demo_strip", withExtension: "csv") else {
            throw CocoaError(.fileNoSuchFile, userInfo: [
                NSLocalizedDescriptionKey: "demo_strip.csv missing from the pulse-demo bundle"
            ])
        }
        return try DemoStrip(contentsOf: url)
    }

    init(contentsOf url: URL, samplingRate: Double = 360) throws {
        let text = try String(contentsOf: url, encoding: .utf8)
        var samples: [Float] = []
        for line in text.split(whereSeparator: \.isNewline).dropFirst() { // skip header
            guard let comma = line.firstIndex(of: ","),
                  let millivolts = Float(line[line.index(after: comma)...].trimmingCharacters(in: .whitespaces))
            else { continue }
            samples.append(millivolts)
        }
        self.samples = samples
        self.samplingRate = samplingRate
    }
}
