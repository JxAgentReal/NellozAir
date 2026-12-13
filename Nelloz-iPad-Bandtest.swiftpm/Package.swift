// swift-tools-version: 5.9

import PackageDescription
import AppleProductTypes

let package = Package(
    name: "Band-Test",
    platforms: [.iOS(.v17)],
    products: [
        .iOSApplication(
            name: "Band-Test",
            targets: ["NellozBandtest"],
            bundleIdentifier: "app.nelloz.bandtest",
            displayVersion: "0.7",
            bundleVersion: "7",
            appIcon: .placeholder(icon: .star),
            accentColor: .presetColor(.blue),
            supportedDeviceFamilies: [.pad],
            supportedInterfaceOrientations: [
                .portrait, .portraitUpsideDown, .landscapeLeft, .landscapeRight
            ],
            capabilities: [
                .bluetoothAlways(purposeString: "Nelloz prüft die direkte Verbindung zu deinem Meta Neural Band.")
            ]
        )
    ],
    targets: [.executableTarget(name: "NellozBandtest", path: "Sources")]
)
