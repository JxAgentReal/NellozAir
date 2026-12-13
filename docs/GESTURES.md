# Windows gesture reference

I use a right-wrist band. Start with a blank document and expendable text. Some gestures inject real shortcuts, including Cut and Close Window. **Alt+S** pauses and resumes control.

| Input | Intended action | Conditions |
| --- | --- | --- |
| Move the wrist | Relative pointer movement | Uses orientation and the local pointer profile |
| Thumb to index | Left click | Hold and move to drag |
| Thumb to middle | Right click | Holding for about 1.05 seconds can send Enter instead |
| Vertical thumb swipe | Scroll | A learned grip can also drive the wheel when calibrated |
| Point | Select | Requires confirmation |
| Peace sign | Cut | Editable text selection required |
| Close a fist | Copy | Select content first and wait for confirmation |
| Open the hand | Paste | Put the caret in the destination within 25 seconds. The clipboard must still match |
| Rotate a grip | Volume | Turn the wrist like a knob |
| One, two, three | Screenshot | Extend little, ring and middle fingers in sequence |
| Little finger tap | Fullscreen | The controller waits briefly for a possible sequence |
| Little then ring tap | Switch window | A single ring tap is part of the sequence |
| Middle finger snap | Undo | Requires confirmation |
| Wiggle fingers | Switch application | Requires confirmation |
| Curl fingers toward you | Zoom in | Palm up |
| Extend fingers away | Zoom out | Palm up |
| Four fingertips to thumb | Close window | Hold the chord. Availability depends on reported contacts |
| Little, ring, middle, index, little | Show desktop | Requires the band to report each contact |

The 13 learned labels are point, peace, grip, spread, one, two, three, little-tap, ring-tap, middle-snap, wiggle, curl-flow and extend-flow. Band contacts, wrist orientation, focus checks and sequences add commands beyond those labels. A recognized pose alone may produce no action.

## Text and modes

- In a supported focused input, write as if holding a pen. The handwriting path uses band scores and word-level English/German correction. Optional LFM correction runs locally.
- With local speech installed, use a left, right, left thumb sequence in an empty field to toggle dictation.
- **Ctrl+Alt+K** switches keyboard mode. **Ctrl+Alt+G** switches game mode. **Ctrl+Alt+R** starts scroll calibration when available.
- Training Studio temporarily takes over band input. Return to Windows control before testing commands.

See [the gesture state machine](../NellozAir-FastPath/nelloz/hand_pose.py), [personal confirmation](../NellozAir-FastPath/nelloz/personal.py) and [Windows dispatch](../NellozAir-FastPath/nelloz/windows.py) for timing and application-specific checks.
