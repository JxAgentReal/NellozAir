import Foundation

struct BandPauseGesture {
    enum Finger: String {
        case index, middle
    }

    struct Match {
        var toggled = false
        var reserved = false
    }

    private let order: [Finger] = [.middle, .middle, .index, .index, .index]
    private var progress = 0
    private var first: Double?
    private var last: Double?
    private var accepted: [Finger: [Double]] = [:]
    private var down: [Finger: Double] = [:]
    private var lockUntil = -Double.infinity

    mutating func receive(_ event: BandGesture) -> Match {
        guard !event.synthetic, let finger = Finger(rawValue: event.finger) else { return Match() }
        let now = event.receivedAt
        guard now.isFinite, now >= lockUntil else { return Match(reserved: true) }
        let raw = event.action
        let derived = event.derivedAction
        if raw == "press" || derived == "buttonPress" {
            if down[finger] == nil { down[finger] = now }
            return Match(reserved: progress != 0)
        }
        if derived == "buttonHold" || derived == "buttonHoldRelease" {
            down.removeValue(forKey: finger)
            resetSequence()
            return Match()
        }
        let release = raw == "release" || derived == "buttonRelease"
        let single = raw == "tap" || raw == "click" || derived == "singleTap"
        let double = raw == "doubletap" || derived == "doubleTap"
        if release {
            guard let start = down.removeValue(forKey: finger), now - start <= 0.40 else {
                return Match(reserved: progress != 0)
            }
        } else if !single && !double {
            return Match(reserved: progress != 0)
        }
        var recent = accepted[finger, default: []].filter { now - $0 <= 0.48 }
        if double {
            var result = Match(reserved: progress != 0)
            let missing = max(0, 2 - recent.count)
            for offset in (0..<missing).reversed() {
                let stamp = now - Double(offset) * 0.12
                let match = record(finger, stamp)
                result.toggled = result.toggled || match.toggled
                result.reserved = result.reserved || match.reserved
                recent.append(stamp)
            }
            accepted[finger] = recent
            return result
        }
        if let latest = recent.last, now - latest < 0.065 {
            return Match(reserved: progress != 0)
        }
        recent.append(now)
        accepted[finger] = recent
        return record(finger, now)
    }

    mutating func record(_ finger: Finger, _ now: Double) -> Match {
        guard now.isFinite, now >= lockUntil else { return Match(reserved: true) }
        if let last, now < last || now - last > 0.58 { resetSequence() }
        if let first, now - first > 1.95 { resetSequence() }
        if finger == order[progress] {
            if progress == 0 { first = now }
            progress += 1
            last = now
            if progress == order.count {
                resetSequence()
                lockUntil = now + 0.20
                return Match(toggled: true, reserved: true)
            }
            return Match(reserved: true)
        }
        resetSequence()
        if finger == .middle {
            progress = 1
            first = now
            last = now
            return Match(reserved: true)
        }
        return Match()
    }

    private mutating func resetSequence() {
        progress = 0
        first = nil
        last = nil
    }
}
