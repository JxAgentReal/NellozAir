import Combine
import CoreBluetooth
import Foundation

private let bandService = CBUUID(string: "FEB8")
private let bandServiceExpanded = CBUUID(string: "0000FEB8-0000-1000-8000-00805F9B34FB")
private let channelCharacteristic = CBUUID(string: "2D41DA7C-82B6-42AA-B34E-E2E01DF8CC1A")

final class BandProbe: NSObject, ObservableObject, CBCentralManagerDelegate, CBPeripheralDelegate, StreamDelegate {
    @Published private(set) var progress: [String] = []
    @Published private(set) var status = "Bereit"
    @Published private(set) var active = false
    @Published private(set) var succeeded = false
    @Published private(set) var closingConnection = false
    @Published private(set) var listening = false
    @Published private(set) var enabled = false
    @Published private(set) var needsEnrollment = false
    let gestures = PassthroughSubject<BandGesture, Never>()
    let scrollHold = PassthroughSubject<Bool, Never>()
    let orientation = PassthroughSubject<SIMD4<Double>, Never>()

    // Bluetooth callbacks and deadlines use the main queue.
    private var central: CBCentralManager?
    private var selectedBand: CBPeripheral?
    private var deadline: DispatchWorkItem?
    private var waitingForRadio = false
    private var port: CBL2CAPPSM?
    private var channel: CBL2CAPChannel?
    private var session: BandSession?
    private var timer: Timer?
    private var outgoing: [Data] = []
    private var bytesSent = 0
    private var bytesReceived = 0
    private var pauseGesture = BandPauseGesture()

    var title: String { "Band-Test 0.7" }

    var report: String {
        ([title] + progress + ["", status]).joined(separator: "\n")
    }

    func start() {
        guard !active, !closingConnection else { return }
        progress = []
        succeeded = false
        needsEnrollment = false
        pauseGesture = BandPauseGesture()
        bytesSent = 0
        bytesReceived = 0
        active = true
        waitingForRadio = true
        status = "Bluetooth wird vorbereitet."
        expires(after: 20, message: "Bluetooth wurde nicht bereit. Prüfe die Freigabe und versuche es erneut.")
        if let central {
            centralManagerDidUpdateState(central)
        } else {
            central = CBCentralManager(delegate: self, queue: nil)
        }
    }

    func stop() {
        guard active else { return }
        finish("Test beendet.")
    }

    func actOnMainButton() {
        if listening {
            pauseGesture = BandPauseGesture()
            toggleInputs()
        } else if active {
            stop()
        } else {
            start()
        }
    }

    func importEnrollment(_ url: URL) {
        do {
            try EnrollmentStore.importFile(url)
            needsEnrollment = false
            status = "Bandkopplung gesichert. Wecke das Band und tippe auf „Aktivieren“."
        } catch {
            status = error.localizedDescription
        }
    }

    private func toggleInputs() {
        enabled.toggle()
        status = enabled ? "Aktiv" : "Pausiert"
    }

    func centralManagerDidUpdateState(_ central: CBCentralManager) {
        if closingConnection && central.state != .poweredOn {
            clearBand()
        }
        guard active else { return }
        switch central.state {
        case .poweredOn:
            guard waitingForRadio else { return }
            waitingForRadio = false
            status = "Warte auf dein Band. Wecke es mit der Bandtaste."
            central.scanForPeripherals(
                withServices: nil, options: [CBCentralManagerScanOptionAllowDuplicatesKey: true]
            )
            expires(after: 30, message: "Band 000Z nicht gefunden. Wecke es in iPad-Nähe und versuche es erneut.")
        case .poweredOff:
            finish("Bluetooth ist ausgeschaltet. Schalte es in den iPad-Einstellungen ein.")
        case .unauthorized:
            finish("Bluetooth-Zugriff fehlt. Erlaube ihn in den Einstellungen und starte den Test erneut.")
        case .unsupported:
            finish("Bluetooth Low Energy steht in dieser Ausführung nicht zur Verfügung. Tippe auf ▶︎ in Swift Playground.")
        default:
            break
        }
    }

    func centralManager(
        _ central: CBCentralManager,
        didDiscover peripheral: CBPeripheral,
        advertisementData: [String: Any],
        rssi RSSI: NSNumber
    ) {
        guard active, selectedBand == nil else { return }
        let names = [advertisementData[CBAdvertisementDataLocalNameKey] as? String, peripheral.name]
        guard names.compactMap({ $0 }).contains(where: isTargetBand) else { return }
        let connectable = advertisementData[CBAdvertisementDataIsConnectable] as? NSNumber
        guard connectable?.boolValue != false else {
            status = "Band 000Z gefunden. Warte auf eine verbindungsbereite Meldung."
            return
        }
        central.stopScan()
        selectedBand = peripheral
        peripheral.delegate = self
        progress.append("✓ Band 000Z gefunden")
        status = "Verbinde per Bluetooth."
        central.connect(peripheral, options: nil)
        expires(after: 15, message: "Das Band hat die Bluetooth-Verbindung noch nicht angenommen.")
    }

    func centralManager(_ central: CBCentralManager, didConnect peripheral: CBPeripheral) {
        guard isCurrent(peripheral) else { return }
        progress.append("✓ Bluetooth-Verbindung aufgebaut")
        status = "Prüfe den Banddienst."
        peripheral.discoverServices([bandService])
        expires(after: 20, message: "Der Banddienst hat nicht geantwortet. Prüfe, ob iPadOS eine Kopplung anfragt.")
    }

    func centralManager(_ central: CBCentralManager, didFailToConnect peripheral: CBPeripheral, error: Error?) {
        guard selectedBand === peripheral else { return }
        clearBand()
        if active {
            finish(errorMessage("Verbindung fehlgeschlagen", error), disconnect: false)
        }
    }

    func centralManager(_ central: CBCentralManager, didDisconnectPeripheral peripheral: CBPeripheral, error: Error?) {
        guard selectedBand === peripheral else { return }
        clearBand()
        if active {
            finish(errorMessage("Bandverbindung wurde beendet", error), disconnect: false)
        }
    }

    func peripheral(_ peripheral: CBPeripheral, didDiscoverServices error: Error?) {
        guard isCurrent(peripheral) else { return }
        guard error == nil, let service = peripheral.services?.first(where: {
            $0.uuid == bandService || $0.uuid == bandServiceExpanded
        }) else {
            finish(errorMessage("Der erwartete Meta-Banddienst ist nicht verfügbar", error))
            return
        }
        progress.append("✓ Meta-Banddienst gefunden")
        status = "Lese die Kanalnummer vom Band."
        peripheral.discoverCharacteristics([channelCharacteristic], for: service)
    }

    func peripheral(
        _ peripheral: CBPeripheral,
        didDiscoverCharacteristicsFor service: CBService,
        error: Error?
    ) {
        guard isCurrent(peripheral) else { return }
        guard error == nil, let characteristic = service.characteristics?.first(where: {
            $0.uuid == channelCharacteristic
        }) else {
            finish(errorMessage("Die Kanalnummer ist nicht verfügbar", error))
            return
        }
        peripheral.readValue(for: characteristic)
    }

    func peripheral(_ peripheral: CBPeripheral, didUpdateValueFor characteristic: CBCharacteristic, error: Error?) {
        guard isCurrent(peripheral), characteristic.uuid == channelCharacteristic else { return }
        guard error == nil, let data = characteristic.value, let decoded = decodePort(data) else {
            finish(errorMessage("Das Band hat keine gültige Kanalnummer geliefert", error))
            return
        }
        guard port == nil else { return }
        port = decoded
        progress.append("✓ Kanalnummer gelesen (\(decoded))")
        status = "Öffne den L2CAP-Kanal."
        peripheral.openL2CAPChannel(decoded)
        expires(after: 12, message: "iPadOS konnte den L2CAP-Kanal nicht rechtzeitig öffnen.")
    }

    func peripheral(_ peripheral: CBPeripheral, didOpen channel: CBL2CAPChannel?, error: Error?) {
        guard isCurrent(peripheral) else { return }
        guard error == nil, let channel, let port, channel.psm == port else {
            finish(errorMessage("L2CAP-Kanal konnte nicht geöffnet werden", error))
            return
        }
        progress.append("✓ L2CAP-Kanal geöffnet")
        guard let enrollment = EnrollmentStore.load() else {
            succeeded = true
            needsEnrollment = true
            finish("Bluetooth-Kanal bestätigt. Für Gesten ist die bestehende Bandkopplung nötig.")
            return
        }
        do {
            let session = try BandSession(enrollment: enrollment)
            self.session = session
            self.channel = channel
            outgoing = [try session.request()]
            status = "Bestätige die Bandkopplung."
            for stream in [channel.inputStream as Stream, channel.outputStream as Stream] {
                stream.delegate = self
                stream.schedule(in: .main, forMode: .common)
                stream.open()
            }
            expires(after: 15, message: "Die Bandkopplung konnte nicht bestätigt werden.", includeSessionProgress: true)
            let clock = Timer(timeInterval: 0.05, repeats: true) { [weak self] _ in
                self?.advanceSession()
            }
            timer = clock
            RunLoop.main.add(clock, forMode: .common)
            try writePending()
        } catch {
            finish(errorMessage("Bandsitzung fehlgeschlagen", error))
        }
    }

    func stream(_ stream: Stream, handle eventCode: Stream.Event) {
        guard active, let channel, let session,
              stream === channel.inputStream || stream === channel.outputStream else { return }
        if eventCode.contains(.errorOccurred) || eventCode.contains(.endEncountered) {
            finish(errorMessage("Bandverbindung beendet", stream.streamError))
            return
        }
        do {
            if eventCode.contains(.hasBytesAvailable) {
                var buffer = [UInt8](repeating: 0, count: 8192)
                let count = channel.inputStream.read(&buffer, maxLength: 8192)
                guard count > 0 else {
                    if count < 0 { finish(errorMessage("Banddaten nicht lesbar", stream.streamError)) }
                    return
                }
                let now = ProcessInfo.processInfo.systemUptime
                bytesReceived += count
                let packet = try session.feed(Data(buffer.prefix(count)), at: now)
                outgoing.append(contentsOf: packet.outgoing)
                for event in packet.events { consume(event, session: session) }
            }
            try writePending()
        } catch {
            finish(errorMessage("Bandsitzung fehlgeschlagen", error))
        }
    }

    private func consume(_ event: BandEvent, session: BandSession) {
        switch event.payload {
        case .connected:
            guard session.authenticatedPackets > 0 else { return }
            deadline?.cancel()
            deadline = nil
            progress.append("✓ Banddaten authentifiziert")
            listening = true
            succeeded = true
            enabled = true
            status = "Aktiv"
        case .gesture(let gesture):
            guard listening else { return }
            let match = pauseGesture.receive(gesture)
            if match.toggled {
                toggleInputs()
            } else if enabled {
                if !match.reserved { gestures.send(gesture) }
            }
        case .dialState(let held):
            if listening { scrollHold.send(held) }
        case .orientation(_, let values):
            if listening && enabled { orientation.send(values) }
        default:
            break
        }
    }

    private func advanceSession() {
        guard active, let session else { return }
        let time = ProcessInfo.processInfo.systemUptime
        for event in session.tick(at: time) { consume(event, session: session) }
        do {
            try writePending()
        } catch {
            finish(errorMessage("Bandsitzung fehlgeschlagen", error))
        }
    }

    private func writePending() throws {
        // The band expects one AirShield record per L2CAP write.
        guard let output = channel?.outputStream, output.hasSpaceAvailable, let record = outgoing.first else { return }
        let count = record.withUnsafeBytes { bytes in
            output.write(bytes.bindMemory(to: UInt8.self).baseAddress!, maxLength: record.count)
        }
        if count < 0 {
            throw output.streamError ?? BandProtocolError("Daten konnten nicht an das Band gesendet werden.")
        }
        bytesSent += count
        guard count != 0 else { return }
        guard count == record.count else {
            throw BandProtocolError("Bluetooth konnte ein Paket nur teilweise senden (\(count)/\(record.count) B).")
        }
        outgoing.removeFirst()
    }

    private func isCurrent(_ peripheral: CBPeripheral) -> Bool {
        active && selectedBand === peripheral
    }

    private func expires(after seconds: TimeInterval, message: String, includeSessionProgress: Bool = false) {
        deadline?.cancel()
        let item = DispatchWorkItem { [weak self] in
            guard let self, self.active else { return }
            if includeSessionProgress, let session = self.session {
                self.finish("\(message) \(session.setupProgress). Gesendet \(self.bytesSent) B, empfangen \(self.bytesReceived) B. Authentifizierte Pakete: \(session.authenticatedPackets). \(session.setupDiagnostics)")
            } else {
                self.finish(message)
            }
        }
        deadline = item
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds, execute: item)
    }

    private func finish(_ message: String, disconnect: Bool = true) {
        deadline?.cancel()
        deadline = nil
        waitingForRadio = false
        active = false
        enabled = false
        listening = false
        status = message
        timer?.invalidate()
        timer = nil
        if let channel {
            for stream in [channel.inputStream as Stream, channel.outputStream as Stream] {
                stream.delegate = nil
                stream.remove(from: .main, forMode: .common)
                stream.close()
            }
        }
        session = nil
        channel = nil
        outgoing.removeAll()
        central?.stopScan()
        if disconnect, let selectedBand, selectedBand.state != .disconnected {
            closingConnection = true
            central?.cancelPeripheralConnection(selectedBand)
        } else {
            clearBand()
        }
    }

    private func clearBand() {
        selectedBand?.delegate = nil
        selectedBand = nil
        port = nil
        closingConnection = false
    }
}

func isTargetBand(_ label: String) -> Bool {
    let name = label.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
    return name.range(of: #"^META\s+BAND[\s-]+[A-Z0-9]*000Z$"#, options: .regularExpression) != nil
}

func decodePort(_ data: Data) -> UInt16? {
    let bytes = Array(data)
    guard bytes.count == 2 else { return nil }
    let port = UInt16(bytes[0]) | (UInt16(bytes[1]) << 8)
    return (0x0080 ... 0x00ff).contains(port) ? port : nil
}

private func errorMessage(_ title: String, _ error: Error?) -> String {
    guard let error else { return title + "." }
    if let parameters = error as? BandEncryptionParametersError {
        return parameters.localizedDescription
    }
    let details = error as NSError
    return "\(title). \(details.localizedDescription) (\(details.domain) \(details.code))"
}
