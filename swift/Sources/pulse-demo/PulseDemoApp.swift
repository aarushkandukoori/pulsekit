import SwiftUI

/// SwiftUI demo: replays the bundled ECG strip through the PulseKit pipeline.
///
///     swift run pulse-demo [path/to/PulseNet.mlpackage]
///
/// Without a model path the app runs in detector-only mode (beat markers, HR,
/// bradycardia alerts); with one, each beat also gets an AAMI class chip.
@main
struct PulseDemoApp: App {
    @StateObject private var engine = DemoEngine()

    var body: some Scene {
        WindowGroup("PulseKit Demo") {
            ContentView()
                .environmentObject(engine)
                .frame(minWidth: 860, minHeight: 460)
                .task { await engine.start() }
        }
    }
}
