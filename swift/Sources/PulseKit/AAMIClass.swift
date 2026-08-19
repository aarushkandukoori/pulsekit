/// The five AAMI EC57 beat classes predicted by PulseNet.
///
/// Raw values match the index order of the model's `beat_logits` output:
/// `["N", "S", "V", "F", "Q"]`.
public enum AAMIClass: Int, CaseIterable, Codable, Sendable {
    case normal = 0
    case supraventricular = 1
    case ventricular = 2
    case fusion = 3
    case unknown = 4

    /// One-letter AAMI label.
    public var label: String {
        switch self {
        case .normal: "N"
        case .supraventricular: "S"
        case .ventricular: "V"
        case .fusion: "F"
        case .unknown: "Q"
        }
    }

    /// Human-readable class name.
    public var displayName: String {
        switch self {
        case .normal: "Normal"
        case .supraventricular: "Supraventricular ectopic"
        case .ventricular: "Ventricular ectopic"
        case .fusion: "Fusion"
        case .unknown: "Unknown"
        }
    }

    public init?(label: String) {
        guard let match = Self.allCases.first(where: { $0.label == label }) else { return nil }
        self = match
    }
}
