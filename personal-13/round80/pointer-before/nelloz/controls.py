"""Mouse routing and word-by-word decoding from live band messages."""

import math
import re
from itertools import product


PRESS = {"press", "buttonPress"}
RELEASE = {"release", "buttonRelease", "buttonHoldRelease"}


def vertical_scroll_swipe(event):
    if event.get("finger") != "thumb" or event.get("synthetic"):
        return 0
    direction = {"buttonUp": "up", "buttonDown": "down"}.get(event.get("derived"), event.get("action"))
    return {"up": -1, "down": 1}.get(direction, 0)


def angle_delta(value, center):
    return (value - center + 180) % 360 - 180


def smooth_ramp(value):
    value = min(1.0, max(0.0, value))
    return value * value * (3 - 2 * value)


def forearm_angles(values):
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        return None
    norm = sum(v * v for v in values)
    if not 0.9 <= norm <= 1.1:
        return None
    w, x, y, z = (v / math.sqrt(norm) for v in values)
    vertical = 2 * (y*z + w*x)
    roll_x, roll_z = 2 * (x*z - w*y), 1 - 2 * (x*x + y*y)
    return (math.degrees(math.atan2(1 - 2 * (x*x + z*z), 2 * (x*y - w*z))),
            math.degrees(math.asin(max(-1, min(1, vertical)))),
            math.degrees(math.atan2(roll_x, roll_z))
            if math.hypot(roll_x, roll_z) >= 0.3 else None)


class Pointer:
    def __init__(self, desktop, gain=12.0, *, invert_y=False, profile=None):
        self.desktop = desktop
        self.gain = gain
        self.invert_y = invert_y
        self.profile = profile
        self.reset()

    def reset(self):
        self.last = None
        self.aim_angle = self.filtered = self.steady = None
        self.fraction = [0.0, 0.0]
        self.gyro = None
        self.gyro_stamp = None
        self.gyro_bias = [0.0, 0.0]
        self.orientation_velocity = (0.0, 0.0)
        self.rate = 0.0
        self.pinch_at = -math.inf

    def pinch(self, now):
        self.pinch_at = now

    def speed(self, values, now, *, stamp=None):
        if len(values) != 3 or not all(math.isfinite(value) for value in values):
            return
        # Local y is along the forearm. Its rotation changes the palm, not the aim.
        if stamp is not None and self.gyro_stamp is not None:
            elapsed = (stamp - self.gyro_stamp) / 1e6
            if elapsed <= 0:
                return
        else:
            elapsed = now - self.gyro[0] if self.gyro else .008
        self.gyro_stamp = stamp
        elapsed = min(.03, max(0, elapsed))
        axes = [values[0] * .07, values[2] * .07]
        relative = [value - bias for value, bias in zip(axes, self.gyro_bias)]
        rate = math.hypot(*relative)
        if rate < 1.05 and self.rate < .8:
            learn = 1 - math.exp(-elapsed / 3)
            self.gyro_bias = [bias + value * learn
                              for bias, value in zip(self.gyro_bias, relative)]
        previous = self.gyro[1] if self.gyro else rate
        self.gyro = (now, previous + (rate - previous) * (1 - math.exp(-elapsed / .025)))

    def reanchor(self, sideways, up, stamp):
        self.last = (sideways, up, stamp)
        self.aim_angle = self.filtered = self.steady = (sideways, up)
        self.orientation_velocity = (0.0, 0.0)
        self.rate = 0.0
        self.fraction = [0.0, 0.0]

    def aim(self, angles, stamp, now, *, scroll=False, defer=False):
        sideways, up, _ = angles
        previous = self.last
        if previous is None:
            self.reanchor(sideways, up, stamp)
            return
        elapsed = (stamp - previous[2]) / 1e6
        if elapsed <= 0:
            return
        azimuth = angle_delta(sideways, previous[0])
        elevation = up - previous[1]
        distance = math.hypot(azimuth, elevation)
        if elapsed > .105 or abs(up) > 75 or abs(previous[1]) > 75 or distance > 12:
            self.reanchor(sideways, up, stamp)
            return
        self.last = (sideways, up, stamp)
        if self.profile:
            dx, dy = self.profile.map_steps(azimuth, elevation)
            self.aim_angle = (self.aim_angle[0] - dx, self.aim_angle[1] - dy)
        else:
            self.aim_angle = (self.aim_angle[0] + azimuth, up)
        # A signed estimate cancels small back-and-forth motion. It also recovers
        # deliberate movement when the projected gyro axes under-read a stroke.
        blend = -math.expm1(-elapsed / .035)
        self.orientation_velocity = tuple(velocity + (step / elapsed - velocity) * blend
                                          for velocity, step in zip(self.orientation_velocity,
                                                                    (azimuth, elevation)))
        steady_rate = math.hypot(*self.orientation_velocity)
        angular_rate = self.gyro[1] if self.gyro and 0 <= now - self.gyro[0] < .08 else 0.0
        # A large rotation seen only by the gyro can come from rolling the hand.
        # Bound its influence on a pointer that is driven by azimuth and elevation.
        responsiveness = max(steady_rate, min(angular_rate, steady_rate * 1.35 + .8))
        cutoff = 3.2 + .42 * min(responsiveness, 70)
        alpha = 1 - math.exp(-2 * math.pi * cutoff * elapsed)
        filtered = tuple(old + alpha * (new - old) for old, new in zip(self.filtered, self.aim_angle))
        angle_rate = math.hypot(*(new - old for new, old in zip(filtered, self.filtered))) / elapsed
        self.filtered = filtered
        rate = min(angle_rate, responsiveness * 1.45 + .6)
        tau = .035 if rate > self.rate else .018
        self.rate += (rate - self.rate) * (1 - math.exp(-elapsed / tau))

        # Let small reversals settle inside a narrow angular envelope. A
        # persistent slow movement still exits it and reaches the pointer.
        radius = .105
        steps = [math.copysign(max(0.0, abs(new - old) - radius), new - old)
                 for new, old in zip(filtered, self.steady)]
        self.steady = tuple(old + step for old, step in zip(self.steady, steps))
        gain = self.gain
        if scroll:
            gain = max(12, self.gain) * 1.2
        elif now - self.pinch_at < .19:
            # Absorb some click-induced sway without locking an ongoing motion.
            settle = (1 - (now - self.pinch_at) / .19) * (1 - smooth_ramp((self.rate - 3) / 9))
            gain *= 1 - .78 * settle
        pixels = [self.fraction[0] - gain * steps[0], self.fraction[1] - gain * steps[1]]
        dx, dy = map(math.trunc, pixels)
        self.fraction = [pixels[0] - dx, pixels[1] - dy]
        if scroll:
            return dy
        if self.invert_y:
            dy = -dy
        if defer:
            return dx, dy
        if dx or dy:
            self.desktop.move(dx, dy)


class Contacts:
    REVERSE_TAP = .48
    TAP_FOLLOWUP = .19
    INDEX_TAP = {"tap", "singleTap", "click"}
    INDEX_HOLD = {"hold", "buttonHold"}
    ENTER_HOLD = 1.05
    CONTEXT_HOLD = 0.65
    DRAG_DELAY = 0.08
    DRAG_DISTANCE = 6
    WHEEL_STEP = 22
    SCROLL_JOIN = .26
    SCROLL_DRAG_GUARD = .20
    SCROLL_CONFIRM = .15
    SCROLL_FAST_CONFIRM = .06
    SCROLL_STABLE = .025
    SCROLL_ELEVATION = 1.2
    SCROLL_VERTICAL_RATIO = 1.5
    SCROLL_FAST_ELEVATION = 3.2
    SCROLL_FAST_RATIO = 1.8
    LEARNED_SCROLL_RATIO = 1.15

    def __init__(self, desktop, pointer, palm_down=-11.3, palm_up=-142.3, *, learned_scroll=False):
        self.desktop = desktop
        self.pointer = pointer
        self.learned_scroll = learned_scroll
        self.palm_down = palm_down
        self.palm_up = palm_up
        self.palm_up_radius = min(54.0, abs(angle_delta(palm_up, palm_down)) * .34)
        self.default_palm = (palm_down, palm_up) == (-11.3, -142.3)
        self.clear()

    def clear(self):
        if getattr(self, "drag", False):
            self.desktop.button("left", False)
        self.pressed_at = None
        self.index_origin = None
        self.reverse_pinch = False
        self.firmware_hold = False
        self.released_click = None
        self.last_index_end = -math.inf
        self.last_drag_end = -math.inf
        self.middle_pressed = False
        self.middle_since = None
        self.middle_used = False
        self.scroll_candidate = None
        self.scroll_source = None
        self.learned_scroll_released = False
        self.scroll_vertical_since = None
        self.scroll_sample = None
        self.scroll_started = None
        self.scroll_claimed = False
        self.drag = False
        self.menu_opened = False
        self.pending_motion = (0, 0)
        self.last_motion = None
        self.last_angles = None
        self.last_edge = -math.inf
        self.roll_up = False
        self.roll_up_since = -math.inf
        self.roll_time = -math.inf
        self.wheel_pixels = 0
        self.last_scroll_swipe = 0, -math.inf
        self.pointer.reset()

    def tick(self, now):
        if self.last_motion is not None and now - self.last_motion > .28:
            self.clear()
        self.resolve_hold(now)
        if (self.middle_since is not None and not self.middle_used and self.pressed_at is None
                and now - self.middle_since >= self.ENTER_HOLD
                and self.last_motion is not None and now - self.last_motion <= .12):
            self.middle_used = True
            self.desktop.enter()

    def resolve_hold(self, now):
        if (self.pressed_at is None or self.scroll_claimed
                or self.drag or self.menu_opened):
            return
        elapsed = now - self.pressed_at
        dx, dy = self.pending_motion
        may_scroll = (self.scroll_candidate is not None
                      and (now - self.scroll_candidate[0] < self.SCROLL_DRAG_GUARD or abs(dy) > abs(dx)))
        may_scroll |= (self.learned_scroll and not self.learned_scroll_released
                       and elapsed < self.SCROLL_DRAG_GUARD)
        if (not self.reverse_pinch and not may_scroll and elapsed >= self.DRAG_DELAY
                and math.hypot(dx, dy) >= self.DRAG_DISTANCE):
            self.stop_scroll()
            self.desktop.button("left", True)
            self.drag = True
            self.desktop.move(*self.pending_motion)
        elif elapsed >= self.CONTEXT_HOLD and self.stationary_index(now):
            self.stop_scroll()
            self.desktop.click("right")
            self.menu_opened = True

    def stationary_index(self, now):
        return ((self.scroll_candidate is None or self.scroll_source == "reverse")
                and self.last_motion is not None
                and now - self.last_motion <= .12
                and math.hypot(*self.pending_motion) < self.DRAG_DISTANCE)

    def update_scroll(self, now):
        if self.pressed_at is None:
            self.stop_scroll()
            return
        if not self.middle_pressed:
            if self.scroll_source == "firmware":
                self.stop_scroll()
            return
        # A late or missing middle release must never consume the next index tap.
        eligible = not (self.middle_used or self.menu_opened or self.drag or self.scroll_claimed)
        self.middle_used = True
        if (eligible and self.last_angles is not None
                and abs(self.pressed_at - self.middle_since) <= self.SCROLL_JOIN):
            self.begin_scroll(now, self.last_angles, "firmware")

    def begin_scroll(self, started, origin, source):
        self.scroll_source = source
        self.scroll_candidate = (started, origin)
        self.scroll_vertical_since = None
        self.scroll_sample = None

    def stop_scroll(self):
        self.scroll_source = None
        self.scroll_candidate = None
        if self.scroll_started is not None:
            self.scroll_started = None
            self.wheel_pixels = 0
            self.pointer.reset()

    def set_scroll_grip(self, confirmed, now):
        """Accept a learned three-finger contact only during a trusted index pinch."""
        if not confirmed or not self.learned_scroll:
            if self.scroll_source == "learned":
                self.stop_scroll()
            return
        if (self.pressed_at is not None and self.index_origin is not None
                and not (self.drag or self.menu_opened or self.scroll_claimed or self.learned_scroll_released)
                and self.scroll_source is None and self.last_motion is not None
                and 0 <= now - self.last_motion <= .25):
            self.begin_scroll(self.pressed_at, self.index_origin, "learned")

    def confirm_scroll(self, angles, now, stamp):
        if self.scroll_candidate is None or self.scroll_sample is not None and stamp <= self.scroll_sample:
            return
        self.scroll_sample = stamp
        started, origin = self.scroll_candidate
        sideways = angle_delta(angles[0], origin[0])
        elevation = angles[1] - origin[1]
        if self.pointer.profile:
            sideways, down = self.pointer.profile.map_steps(sideways, elevation)
            elevation = -down
        displacement, sideways = abs(elevation), abs(sideways)
        learned = self.scroll_source == "learned"
        vertical_ratio = self.LEARNED_SCROLL_RATIO if learned else self.SCROLL_VERTICAL_RATIO
        fast_ratio = self.LEARNED_SCROLL_RATIO if learned else self.SCROLL_FAST_RATIO
        if displacement < max(self.SCROLL_ELEVATION, vertical_ratio * sideways):
            self.scroll_vertical_since = None
            return
        direction = 1 if elevation > 0 else -1
        if self.scroll_vertical_since is None or self.scroll_vertical_since[1] != direction:
            self.scroll_vertical_since = now, direction
            return
        if now - self.scroll_vertical_since[0] < self.SCROLL_STABLE:
            return
        fast = (now - started >= self.SCROLL_FAST_CONFIRM
                and displacement >= max(self.SCROLL_FAST_ELEVATION, fast_ratio * sideways))
        if not fast and now - started < self.SCROLL_CONFIRM:
            return
        self.scroll_candidate = None
        self.scroll_claimed = True
        self.scroll_started = now
        self.pending_motion = (0, 0)
        self.wheel_pixels = 0
        self.pointer.reset()
        self.desktop.scroll(direction)

    def contact(self, pressed, now, synthetic=False, *, tap=False, hold_release=False):
        if pressed:
            if synthetic or self.pressed_at is not None or now - self.roll_time > .25:
                return
            self.pressed_at = self.last_edge = now
            self.index_origin = self.last_angles
            self.reverse_pinch = self.roll_up
            self.firmware_hold = False
            self.released_click = None
            self.wheel_pixels = 0
            self.scroll_claimed = False
            self.learned_scroll_released = False
            self.menu_opened = False
            self.pending_motion = (0, 0)
            if self.reverse_pinch:
                self.pointer.reset()
                if self.index_origin is not None:
                    self.begin_scroll(now, self.index_origin, "reverse")
            else:
                self.pointer.pinch(now)
            self.update_scroll(now)
            return
        if self.pressed_at is None:
            if not synthetic:
                self.confirm_released_click(now)
            return
        if self.drag:
            self.desktop.button("left", False)
            self.last_drag_end = now
        elif not self.scroll_claimed and not self.menu_opened:
            reverse = self.reverse_pinch or (self.roll_up and now - self.roll_up_since >= .035
                                             and now - self.roll_time <= .18)
            held = self.firmware_hold or hold_release
            duration = now - self.pressed_at
            cutoff = self.REVERSE_TAP if reverse else self.CONTEXT_HOLD
            side = None
            if (held or reverse and duration >= cutoff) and self.stationary_index(now):
                side = "right"
            elif tap or not held and duration < cutoff:
                side = "right" if reverse else "left"
            if side:
                if synthetic:
                    self.released_click = now, side
                else:
                    self.desktop.click(side)
        if self.reverse_pinch:
            self.pointer.reset()
        self.last_edge = self.last_index_end = now
        self.pressed_at = None
        self.index_origin = None
        self.drag = self.reverse_pinch = self.firmware_hold = False
        self.update_scroll(now)
        self.scroll_claimed = False
        self.menu_opened = False
        self.pending_motion = (0, 0)

    def confirm_released_click(self, now):
        released = self.released_click
        self.released_click = None
        if released is None or now - released[0] > self.TAP_FOLLOWUP:
            return False
        self.desktop.click(released[1])
        self.last_edge = self.last_index_end = now
        return True

    def standalone_tap(self, now):
        if self.confirm_released_click(now) or now - self.roll_time > .25:
            return
        reversed_after_drag = (self.roll_up
                               and self.last_index_end == self.last_drag_end
                               and self.last_drag_end < self.roll_up_since <= now - .04)
        if now - self.last_index_end <= self.TAP_FOLLOWUP and not reversed_after_drag:
            return
        self.last_edge = self.last_index_end = now
        self.pointer.pinch(now)
        self.desktop.click("right" if self.roll_up else "left")

    def gesture(self, event, now):
        steps = vertical_scroll_swipe(event)
        if steps:
            previous, last = self.last_scroll_swipe
            if self.pressed_at is None and (steps != previous or now - last >= .12):
                self.last_scroll_swipe = steps, now
                self.last_edge = now
                self.desktop.scroll(steps)
            return
        kinds = (event.get("action"), event.get("derived"))
        synthetic = event.get("synthetic", False)
        scroll_released = self.scroll_claimed and not synthetic and "partialRelease" in kinds
        if event["finger"] == "middle":
            tap_ended = not synthetic and self.INDEX_TAP.intersection(kinds)
            if RELEASE.intersection(kinds) or tap_ended or scroll_released:
                if self.learned_scroll and self.pressed_at is not None and not synthetic:
                    self.learned_scroll_released = True
                    if self.scroll_source == "learned":
                        self.stop_scroll()
                if self.middle_pressed:
                    self.middle_pressed = False
                    self.middle_since = None
                    self.update_scroll(now)
            elif PRESS.intersection(kinds) and not synthetic and not self.middle_pressed:
                self.middle_pressed = True
                self.middle_since = now
                self.middle_used = False
                self.update_scroll(now)
            return
        if event["finger"] != "index":
            return
        if self.INDEX_TAP.intersection(kinds) and not synthetic:
            if self.pressed_at is not None:
                self.contact(False, now, tap=True)
            else:
                self.standalone_tap(now)
        elif RELEASE.intersection(kinds) or scroll_released:
            self.contact(False, now, synthetic, hold_release="buttonHoldRelease" in kinds)
        elif (PRESS | self.INDEX_HOLD).intersection(kinds) and not synthetic:
            hold = bool(self.INDEX_HOLD.intersection(kinds))
            if not hold or now - self.last_index_end > self.TAP_FOLLOWUP:
                self.contact(True, now)
                if self.pressed_at is not None and hold:
                    self.firmware_hold = True

    def motion(self, event, now, *, track_only=False):
        if event["type"] == "gyro":
            self.pointer.speed(event["values"], now, stamp=event.get("at"))
            return
        angles = forearm_angles(event["values"])
        if angles is None:
            return
        self.last_motion = now
        self.last_angles = angles
        if angles[2] is not None:
            radius = self.palm_up_radius + (8 if self.roll_up else 0)
            roll_up = abs(angle_delta(angles[2], self.palm_up)) <= radius
            if self.default_palm:
                reverse_from_down = 145 if not self.roll_up else 137
                roll_up |= abs(angle_delta(angles[2], self.palm_down)) >= reverse_from_down
            if roll_up and not self.roll_up:
                self.roll_up_since = now
            self.roll_up = roll_up
            self.roll_time = now
        if track_only:
            return
        self.confirm_scroll(angles, now, event["at"])
        scrolling = self.scroll_started is not None
        pending = self.pressed_at is not None and not self.drag and not scrolling
        movement = self.pointer.aim(angles, event["at"], now, scroll=scrolling, defer=pending)
        if pending and movement and not self.menu_opened:
            x, y = self.pending_motion
            dx, dy = movement
            self.pending_motion = (x + dx, y + dy)
            self.resolve_hold(now)
        if scrolling and movement:
            self.wheel_pixels += movement
            if now - self.scroll_started >= .06:
                steps = math.trunc(self.wheel_pixels / self.WHEEL_STEP)
                if steps:
                    self.wheel_pixels -= steps * self.WHEEL_STEP
                    self.desktop.scroll(-steps)


BLANK, PAUSE, SPACE, UNDERSCORE, BACKSPACE = 99, 87, 96, 88, 94
SYMBOLS = """abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"""


PUNCTUATION = frozenset(SYMBOLS.index(char) for char in ".,!?;:")
LETTER_SHAPES = str.maketrans({"0": "o", "1": "i", "5": "s"})


class Bilingual:
    def __init__(self, frequency=None):
        self.frequency = frequency

    def best(self, word):
        if self.frequency is None or not word.isascii() or not word.isalpha():
            return word
        lower = word.lower()
        # The firmware's alphabet is ASCII. Restore diacritics only when a
        # German dictionary strongly supports the resulting word.
        alternatives = [[ch, {"a": "ä", "o": "ö", "u": "ü"}.get(ch, ch)] if ch in "aou" else [ch]
                        for ch in lower]
        spellings = {lower}
        if sum(len(choices) > 1 for choices in alternatives) <= 6:
            spellings.update("".join(chars) for chars in product(*alternatives))
        for plain, accented in (("ae", "ä"), ("oe", "ö"), ("ue", "ü"), ("ss", "ß")):
            spellings.update(re.sub(plain, accented, item) for item in tuple(spellings))
        base = max(self.frequency(lower, "en"), self.frequency(lower, "de"))
        best_score, suggestion = max((self.frequency(item, "de"), item) for item in spellings)
        if suggestion == lower or best_score < max(3.0, base + 0.55):
            return word
        return suggestion.upper() if word.isupper() else suggestion.capitalize() if word.istitle() else suggestion

    def vocabulary(self, word):
        if self.frequency is None:
            return 0
        return max(self.frequency(word, "de"), self.frequency(word, "en"))

    def fragment_start(self, word):
        if len(word) == 1:
            return word.isalpha()
        if not 2 <= len(word) <= 3:
            return False
        if word.isalpha():
            return bool(self.frequency and self.vocabulary(word) < 3.8)
        converted = word.translate(LETTER_SHAPES)
        return converted.isalpha() and self.vocabulary(word) < 2.8

    def join_fragments(self, parts):
        originals = [part.rstrip(".,!?;:") for part in parts]
        if len(originals) < 2 or not self.fragment_start(originals[0]):
            return None
        if any(not part or len(part) > 3 or not part.isalnum() for part in originals):
            return None
        if any(piece != bare for piece, bare in zip(parts[:-1], originals[:-1])):
            return None
        single_letters = sum(len(part) == 1 and part.isalpha() for part in originals)
        combined = "".join(originals)
        if single_letters == len(originals) >= 3:
            return combined + parts[-1][len(originals[-1]):]
        # A stray single letter or a digit shaped like a letter is stronger
        # evidence for a broken word than two nearby ordinary short words.
        has_digit = any(char.isdigit() for char in combined)
        if not has_digit and not any(len(part) == 1 and part.lower() not in ("a", "i") for part in originals):
            return None
        normalized = combined.translate(LETTER_SHAPES) if has_digit else combined
        if not normalized.isalpha() or not 4 <= len(normalized) <= 16:
            return None
        spelling = self.reconstructed_guess(normalized)
        if self.vocabulary(spelling) >= 3.4:
            return spelling + parts[-1][len(originals[-1]):]
        return None

    def reconstructed_guess(self, word):
        if self.frequency is None or not word.isalpha() or not 4 <= len(word) <= 16:
            return word
        lower = word.lower()
        if self.vocabulary(lower) >= 2.0:
            return word
        alphabet = "abcdefghijklmnopqrstuvwxyzäöüß"
        nearby = {lower[:pos] + char + lower[pos + 1:]
                  for pos in range(len(lower)) for char in alphabet if char != lower[pos]}
        ranked = sorted(((self.vocabulary(item), item) for item in nearby), reverse=True)
        if ranked[0][0] >= 3.4 and ranked[0][0] - ranked[1][0] >= .6:
            suggestion = ranked[0][1]
            return suggestion.upper() if word.isupper() else suggestion
        return word

    def candidates(self, draft, variants, *, reconstructed=False):
        if self.frequency is None or not draft.isalpha():
            return (draft,)
        beam = [("", 0.0)]
        for choices in variants:
            beam = sorted(((prefix + char, cost + penalty)
                           for prefix, cost in beam for char, penalty in choices),
                          key=lambda item: (item[1], item[0]))[:20]
        raw_strength = self.vocabulary(draft)
        ranked = {draft: raw_strength / 2}
        for word, penalty in beam:
            for form in {word, self.best(word)}:
                frequency = self.vocabulary(form)
                if frequency >= 2.8:
                    ranked[form] = max(ranked.get(form, -math.inf), frequency / 2 - penalty)
        if 3 <= len(draft) <= 16 and raw_strength < 3.8:
            lower = draft.lower()
            alphabet = "abcdefghijklmnopqrstuvwxyzäöüß"
            edits = set()
            for pos in range(len(lower) + 1):
                a, b = lower[:pos], lower[pos:]
                if b:
                    edits.add(a + b[1:])
                    edits.update(a + c + b[1:] for c in alphabet)
                if len(b) > 1:
                    edits.add(a + b[1] + b[0] + b[2:])
                edits.update(a + c + b for c in alphabet)
            for word in sorted(edits):
                level = self.vocabulary(word)
                if level >= max(3.4 if reconstructed else 3.9, raw_strength + .35):
                    if draft.isupper():
                        word = word.upper()
                    elif draft.istitle():
                        word = word.capitalize()
                    ranked.setdefault(word, level / 2 - .55)
        alternatives = sorted((word for word in ranked if word != draft),
                              key=lambda word: (-ranked[word], word))
        return (draft, *alternatives[:5])


class Handwriting:
    def __init__(self, desktop, language, pause=.52, output=None, calibration=()):
        self.desktop = desktop
        self.language = language
        self.pause = pause
        self.output = output
        self.calibration = calibration
        self.clear()

    def clear(self):
        self.symbol = BLANK
        self.candidate = None
        self.best_margin = 0.0
        self.buffer = []
        self.variants = []
        self.breaks = []
        self.frame_choices = ()
        self.preview_key = None
        self.focus = None
        self.last_letter = None

    @property
    def writing(self):
        return self.focus is not None

    def finish_symbol(self):
        token, margin = self.candidate, self.best_margin
        self.candidate = None
        if token is None or margin < 0.42:
            return False
        if token == BACKSPACE:
            if self.buffer:
                self.buffer.pop()
                self.variants.pop()
                self.breaks = [stop for stop in self.breaks if stop < len(self.buffer)]
        elif 0 <= token < 62 or token in PUNCTUATION:
            self.buffer.append(SYMBOLS[token])
            self.variants.append(self.frame_choices or ((SYMBOLS[token], 0.0),))
        elif token in (SPACE, UNDERSCORE):
            return True
        return False

    def push(self, values, now, focus):
        if focus is None or self.focus is not None and self.focus != focus:
            self.clear()
        if focus is None or len(values) % 100 != 0:
            return
        for offset in range(0, len(values), 100):
            frame = list(values[offset: offset + 100])
            if not all(math.isfinite(x) for x in frame):
                continue
            frame[BLANK] -= 1.609438
            if self.calibration and max(frame[:52]) >= max(frame[52:]):
                for index, boost in self.calibration:
                    frame[index] += boost
                    frame[index + 26] += boost
            top = max(range(100), key=frame.__getitem__)
            def group(index):
                return index % 26 if index < 52 else 14 if index == 52 else SPACE if index == UNDERSCORE else index
            chosen = group(top)
            margin = frame[top] - max(value for i, value in enumerate(frame) if group(i) != chosen)
            if chosen != self.symbol:
                if self.finish_symbol():
                    self.boundary(focus)
                self.symbol = chosen
            if top < 62 or top in PUNCTUATION or top in (SPACE, UNDERSCORE, BACKSPACE):
                if self.candidate is None or margin > self.best_margin:
                    self.candidate = top
                    self.best_margin = margin
                    if top < 52:
                        choices = [(SYMBOLS[top], 0.0)]
                        candidates = sorted(range(26), key=lambda i: max(frame[i], frame[i+26]), reverse=True)
                        for item in candidates:
                            cost = frame[top] - max(frame[item], frame[item+26])
                            if item != top % 26 and 0 <= cost <= 2.8:
                                letter = SYMBOLS[item]
                                choices.append((letter.upper() if top >= 26 else letter, cost))
                            if len(choices) == 3:
                                break
                        self.frame_choices = tuple(choices)
                    else:
                        self.frame_choices = (((SYMBOLS[top], 0.0),)
                                              if top < 62 or top in PUNCTUATION else ())
                if (top < 62 or top in PUNCTUATION) and margin >= 0.42:
                    self.focus = focus
                    self.last_letter = now

    def boundary(self, focus):
        start = self.breaks[-1] if self.breaks else 0
        part = self.buffer[start:]
        if part and self.hold_fragment():
            self.breaks.append(len(self.buffer))
        elif part:
            self.flush(focus)

    def hold_fragment(self):
        start = self.breaks[-1] if self.breaks else 0
        tail = "".join(self.buffer[start:])
        if not tail:
            return bool(self.breaks)
        if len(self.breaks) >= 15 or len(self.buffer) > 16:
            return False
        if self.language.fragment_start(tail):
            return True
        if not self.breaks or len(tail) > 3 or not tail.isalnum():
            return False
        first = "".join(self.buffer[:self.breaks[0]])
        return first.lower() not in ("i", "a") and self.language.fragment_start(first)

    def drafts(self, *, preview=False):
        buffer = self.buffer[:]
        variants = self.variants[:]
        if preview and self.candidate is not None and self.best_margin >= .42:
            token = self.candidate
            if token < 62 or token in PUNCTUATION:
                letter = SYMBOLS[token]
                buffer.append(letter)
                variants.append(self.frame_choices or ((letter, 0.0),))
        cuts = (0, *self.breaks, len(buffer))
        parts = [("".join(buffer[a:b]), tuple(variants[a:b])) for a, b in zip(cuts, cuts[1:]) if a < b]
        if len(parts) >= 2:
            merged = self.language.join_fragments([word for word, _ in parts])
            if merged:
                options = tuple(option for _, choices in parts for option in choices)
                return [(merged, options, True)]
        results = []
        run = []
        for word, choices in [*parts, ("", ())]:
            letters = word.rstrip(".,!?;:")
            if len(letters) == 1 and letters.isalpha():
                run.append((word, choices))
                if word == letters:
                    continue
                word = ""
            if len(run) >= 3:
                results.append(("".join(item for item, _ in run),
                                tuple(choice for _, options in run for choice in options), True))
            else:
                results.extend((item, options, False) for item, options in run)
            run.clear()
            if word:
                results.append((word, choices, False))
        return results

    def prepare_word(self, word, variants, reconstructed):
        bare = word.rstrip(".,!?;:")
        suffix = word[len(bare):]
        if reconstructed:
            bare = self.language.reconstructed_guess(bare)
        if bare.lower() == "i" and not reconstructed:
            bare = "I"
        return self.language.best(bare), variants[:len(bare)], reconstructed, suffix

    def tick(self, now, focus):
        if self.writing and focus != self.focus:
            self.clear()
        elif self.last_letter is not None and now - self.last_letter >= self.pause:
            self.finish_symbol()
            if not self.hold_fragment() or now - self.last_letter >= max(1.05, self.pause):
                self.flush(focus)
            else:
                self.boundary(focus)
                self.symbol = BLANK
        if self.output and self.last_letter is not None and now - self.last_letter >= .19:
            words = self.drafts(preview=True)
            if len(words) == 1:
                key = words[0]
                if key != self.preview_key:
                    word, variants, reconstructed, suffix = self.prepare_word(*key)
                    if self.output.prefetch(word, variants, self.language, focus,
                                            reconstructed=reconstructed, suffix=suffix):
                        self.preview_key = key

    def flush(self, focus):
        if self.buffer and focus is not None and focus == self.focus:
            for draft in self.drafts():
                word, variants, reconstructed, suffix = self.prepare_word(*draft)
                if self.output:
                    self.output.submit(word, variants, self.language, focus,
                                       reconstructed=reconstructed, suffix=suffix)
                else:
                    self.desktop.word(word + suffix + " ", focus)
        self.clear()
