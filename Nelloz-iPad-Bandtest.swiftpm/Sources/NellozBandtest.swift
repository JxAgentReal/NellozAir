import SwiftUI
import UIKit
import UniformTypeIdentifiers

@main
struct NellozBandtestApp: App {
    var body: some Scene {
        WindowGroup { NellozView() }
    }
}

private enum Row: String, CaseIterable {
    case power, pointer, click, scroll
}

private struct HitAreas: PreferenceKey {
    static var defaultValue: [Row: Anchor<CGRect>] { [:] }

    static func reduce(value: inout [Row: Anchor<CGRect>], nextValue: () -> [Row: Anchor<CGRect>]) {
        value.merge(nextValue(), uniquingKeysWith: { _, latest in latest })
    }
}

private struct NellozView: View {
    @StateObject private var probe = BandProbe()
    @Environment(\.scenePhase) private var scenePhase
    @AppStorage("nelloz.pointer") private var pointer = true
    @AppStorage("nelloz.click") private var click = true
    @AppStorage("nelloz.scroll") private var scroll = true
    @State private var motion = InputMotion()
    @State private var clicks = GestureRouter()
    @State private var scrollGestures = GestureRouter()
    @State private var askForIdentity = false
    @State private var chooseIdentity = false

    var body: some View {
        NavigationStack {
            ScrollViewReader { reader in
                Form {
                    Section {
                        Button {
                            probe.actOnMainButton()
                        } label: {
                            Label(powerTitle, systemImage: "power")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)
                        .disabled(probe.closingConnection)
                        .bandTarget(.power)
                    } footer: {
                        Text(probe.status)
                            .textSelection(.enabled)
                            .accessibilityIdentifier("band-status")
                    }

                    Section {
                        Toggle("Zeiger", isOn: $pointer).bandTarget(.pointer)
                        Toggle("Klicken", isOn: $click).bandTarget(.click)
                        Toggle("Scrollen", isOn: $scroll).bandTarget(.scroll)
                    }
                    .toggleStyle(.switch)
                }
                .overlayPreferenceValue(HitAreas.self) { anchors in
                    GeometryReader { geometry in
                        let point = CGPoint(x: motion.position.x * geometry.size.width,
                                            y: motion.position.y * geometry.size.height)
                        Image(systemName: "cursorarrow")
                            .font(.system(size: 28, weight: .semibold))
                            .foregroundStyle(Color.accentColor)
                            .shadow(color: .primary.opacity(0.30), radius: 2)
                            .opacity(probe.enabled && pointer ? 1 : 0)
                            .position(point)
                            .accessibilityHidden(true)
                            .onReceive(probe.gestures) { event in
                                guard probe.enabled && pointer && click && !(scroll && motion.scrollHeld),
                                      clicks.gesture(from: event, now: event.receivedAt) == .tap(.indexTap)
                                else { return }
                                if let row = Row.allCases.first(where: { row in
                                    anchors[row].map { geometry[$0].contains(point) } ?? false
                                }) { select(row) }
                            }
                    }
                    .allowsHitTesting(false)
                }
                .onReceive(probe.scrollHold) { held in
                    motion.setScrollHeld(held)
                }
                .onReceive(probe.gestures) { event in
                    guard probe.enabled, scroll, event.finger == "thumb",
                          case .swipe(let direction)? = scrollGestures.gesture(from: event, now: event.receivedAt) else { return }
                    switch direction {
                    case .up: reader.scrollTo(Row.scroll, anchor: .bottom)
                    case .down: reader.scrollTo(Row.power, anchor: .top)
                    default: break
                    }
                }
                .onReceive(probe.orientation) { angles in
                    if let delta = motion.update(angles, movesPointer: pointer, scrolls: scroll) {
                        reader.scrollTo(delta < 0 ? Row.power : Row.scroll,
                                        anchor: delta < 0 ? .top : .bottom)
                    }
                }
            }
            .navigationTitle(probe.title)
            .navigationBarTitleDisplayMode(.inline)
        }
        .onChange(of: probe.enabled) { _, value in
            motion.reset()
            clicks.reset()
            scrollGestures.reset()
            if probe.listening {
                UIAccessibility.post(notification: .announcement, argument: value ? "Nelloz aktiv" : "Nelloz pausiert")
            }
        }
        .onChange(of: probe.needsEnrollment) { _, needed in
            if needed { askForIdentity = true }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { probe.stop() }
        }
        .confirmationDialog("Bandkopplung", isPresented: $askForIdentity, titleVisibility: .visible) {
            Button("Datei auswählen") { chooseIdentity = true }
            Button("Später", role: .cancel) {}
        } message: {
            Text("Der Bluetooth-Kanal ist erreichbar. Wähle die Datei deiner bestehenden Bandkopplung, um Gesten zu empfangen.")
        }
        .fileImporter(isPresented: $chooseIdentity, allowedContentTypes: [.json]) { result in
            if case .success(let url) = result { probe.importEnrollment(url) }
        }
    }

    private var powerTitle: String {
        if probe.enabled { return "Deaktivieren" }
        if probe.listening { return "Aktivieren" }
        return probe.active ? "Abbrechen" : "Aktivieren"
    }

    private func select(_ row: Row) {
        switch row {
        case .power: probe.actOnMainButton()
        case .pointer: pointer.toggle()
        case .click: click.toggle()
        case .scroll: scroll.toggle()
        }
    }
}

private extension View {
    func bandTarget(_ row: Row) -> some View {
        id(row).anchorPreference(key: HitAreas.self, value: .bounds) { [row: $0] }
    }
}

private struct InputMotion {
    var position = CGPoint(x: 0.5, y: 0.5)
    private var baseline: SIMD2<Double>?
    private var remainder = 0.0
    private(set) var scrollHeld = false

    mutating func reset() {
        baseline = nil
        remainder = 0
        scrollHeld = false
    }

    mutating func setScrollHeld(_ held: Bool) {
        guard scrollHeld != held else { return }
        scrollHeld = held
        remainder = 0
    }

    mutating func update(_ q: SIMD4<Double>, movesPointer: Bool, scrolls: Bool) -> Int? {
        let w = q.x, x = q.y, y = q.z, z = q.w
        let norm = w * w + x * x + y * y + z * z
        guard (0.90...1.10).contains(norm) else { return nil }
        let vertical = min(1.0, max(-1.0, 2 * (y * z + w * x) / norm))
        let angle = SIMD2(atan2(norm - 2 * (x * x + z * z), 2 * (x * y - w * z)), asin(vertical))
        let previous = baseline
        baseline = angle
        guard let previous, abs(angle.y) < 1.28 else { return nil }
        let horizontal = (angle.x - previous.x).remainder(dividingBy: 2 * .pi)
        let elevation = angle.y - previous.y
        guard hypot(horizontal, elevation) < 0.20 else { return nil }
        if scrolls && scrollHeld {
            remainder += elevation
            if abs(remainder) >= 0.13 {
                let direction = remainder > 0 ? -1 : 1
                remainder = 0
                return direction
            }
        } else if movesPointer {
            position.x = min(0.99, max(0.01, position.x - CGFloat(horizontal) * 1.12))
            position.y = min(0.99, max(0.01, position.y - CGFloat(elevation) * 1.25))
        }
        return nil
    }
}
