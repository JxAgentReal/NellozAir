import CryptoKit
import Foundation
import Security

enum EnrollmentStore {
    private static let query: [String: Any] = [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: "app.nelloz.bandtest.identity",
        kSecAttrAccount as String: "Meta Band 000Z"
    ]

    private struct Stored: Codable {
        let appPrivateKey: Data
        let bandPublicKey: Data
    }

    enum ImportError: LocalizedError {
        case format, keychain

        var errorDescription: String? {
            switch self {
            case .format: return "Die Datei enthält keine vollständige bestehende Bandkopplung."
            case .keychain: return "Die Kopplung ließ sich im iPad-Schlüsselbund nicht sichern."
            }
        }
    }

    static func load() -> BandEnrollmentIdentity? {
        var read = query
        read[kSecReturnData as String] = true
        read[kSecMatchLimit as String] = kSecMatchLimitOne
        var result: CFTypeRef?
        guard SecItemCopyMatching(read as CFDictionary, &result) == errSecSuccess,
              let data = result as? Data else { return nil }
        return try? parse(data)
    }

    static func importFile(_ url: URL) throws {
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }
        let attributes = try url.resourceValues(forKeys: [.fileSizeKey])
        guard let size = attributes.fileSize, (1...8192).contains(size) else { throw ImportError.format }
        let identity = try parse(Data(contentsOf: url))
        guard let bandPublicKey = identity.bandPublicKey else { throw ImportError.format }
        let data = try JSONEncoder().encode(Stored(
            appPrivateKey: identity.privateKey.rawRepresentation,
            bandPublicKey: Data(bandPublicKey.x963Representation.dropFirst())
        ))
        var insert = query
        insert[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        insert[kSecValueData as String] = data
        let result = SecItemAdd(insert as CFDictionary, nil)
        if result == errSecDuplicateItem {
            guard SecItemUpdate(query as CFDictionary,
                                [kSecValueData as String: data] as CFDictionary) == errSecSuccess
            else { throw ImportError.keychain }
        } else if result != errSecSuccess {
            throw ImportError.keychain
        }
    }

    private static func parse(_ data: Data) throws -> BandEnrollmentIdentity {
        if let exported = try? BandIdentity.record(data) {
            return BandEnrollmentIdentity(privateKey: exported.privateKey, bandPublicKey: exported.bandPublicKey)
        }
        guard let stored = try? JSONDecoder().decode(Stored.self, from: data),
              stored.appPrivateKey.count == 32, stored.bandPublicKey.count == 64,
              let signing = try? P256.Signing.PrivateKey(rawRepresentation: stored.appPrivateKey),
              let band = try? P256.Signing.PublicKey(x963Representation: Data([4]) + stored.bandPublicKey)
        else { throw ImportError.format }
        return BandEnrollmentIdentity(privateKey: signing, bandPublicKey: band)
    }
}
