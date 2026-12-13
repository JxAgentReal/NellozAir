# NellozAir

I'm building a local Windows controller for the Meta Neural Band. I wear it on my right wrist, steer the pointer with my hand, click with finger contacts and run commands from muscle activity. I can select text, close my hand to copy it, move to another field and open my hand to paste. The system checks the selection, clipboard and destination before sending the command.

My goal is to make the controls useful during ordinary movement. Training Studio records gestures and everyday activity separately so I can measure both missed commands and accidental ones.

[Download v0.26.0](https://github.com/JxAgentReal/NellozAir/releases/tag/v0.26.0) · [Models](docs/MODELS.md) · [Benchmarks](docs/BENCHMARKS.md) · [Gestures](docs/GESTURES.md)

## What runs where

- **InstantConnect** runs in my Windows session at sign-in. It watches for the configured band through WSL and BlueZ, authenticates with an existing local identity and retries after disconnection. Wake the band with its button when needed.
- **FastPath** receives orientation, band gestures, handwriting scores and eight channels of surface EMG at 2,048 Hz. A separate worker evaluates the personalized model. The Windows process checks context and sends mouse and keyboard events.
- **Training Studio** runs on localhost. It takes over the same BlueZ stream while Windows control is suspended. It supports guided and custom practice, timing and repetition controls, everyday negatives, blind rounds, scrolling, band gestures, fist/open training and handwriting work.
- **Personalized 260** is the default Windows model. My latest six-gesture replay produced 104 hits on 108 cues, one extra detection and four misses. A separate four-minute everyday replay still triggered three commands. These are development results for one wearer.
- **Public-data research** includes a 13-class pose pipeline and several independent EMG classifiers. I'm studying how well they transfer across wearers. The public pose model performed poorly when replayed on my consumer band.

## Install on Windows

Use Git, GitHub CLI with access to this private repository, and 64-bit Python 3.13 with the Windows Python launcher. Start in a new directory. Keep an existing working installation separate.

```powershell
gh auth login
gh auth setup-git
git clone --branch v0.26.0 https://github.com/JxAgentReal/NellozAir.git
cd NellozAir
.\setup.ps1
```

Setup creates an isolated Python environment, downloads the 360 MB runtime archive, verifies its SHA-256 and each member, then sends a neutral frame through the worker. For a manually downloaded `nelloz260-runtime.zip` use `.\setup.ps1 -ModelDirectory C:\Downloads`. Optional `-Speech` and `-Handwriting` switches fetch local dictation and handwriting correction dependencies.

### Configure the band

The hardware path requires WSL 2, a compatible Bluetooth adapter shared via usbipd-win, the adapter's firmware, BlueZ, D-Bus, python3-dbus, python3-gi and Bun inside Linux. The selected Linux account must already have an authorized Kinesis band identity. Cloning the project cannot create that identity. Passing an adapter to WSL takes it away from Windows Bluetooth for that session. Use a separate adapter if other devices depend on it.

Check `wsl -l -v` and `usbipd list`. Replace all four example values below with your own. Only one controller should own the adapter. Run the diagnostic before enabling the service.

```powershell
py -3.13 device.py --distro Ubuntu --user banduser --usb 8087:0037 --name "Meta Band-ABCDEF"
.\nellozair.cmd doctor --distro Ubuntu --user banduser --usb 8087:0037 --name "Meta Band-ABCDEF" --emg --writing
.\InstantConnect.ps1 -Mode Enable
.\InstantConnect.ps1 -Mode Status
```

InstantConnect registers a limited, current-user task. It checks for a conflicting earlier Nelloz background task. **Alt+S** pauses and resumes input. Use `.\InstantConnect.ps1 -Mode Disable` to stop the controller and disable startup. Keep the installation in place while the task is enabled.

### Open Training Studio

```powershell
.\nellozair.cmd studio
```

Open [custom training](http://127.0.0.1:54000/?modus=gesten&bereich=custom) on the same PC. Keep InstantConnect running for band capture. Wait for live EMG, choose the gestures and repetitions, and record everyday activity separately. Return control with **Zur Windows-Steuerung**. The existing controls and spoken prompts are in German. New recordings stay under `local/training`. Capturing a session never automatically replaces the deployed model.

## Project map

| Directory | Contents |
| --- | --- |
| [NellozAir-FastPath](NellozAir-FastPath) | TypeScript bridge, Windows control, tests and replay tools |
| [studio](studio) | Capture server, browser client and training tools |
| [personal-13](personal-13) | Classifiers, command confirmation, training and evaluation |
| [public_only](personal-13/public_only) | Public-data training and transfer experiments |
| [research](research) and [benchmarks](benchmarks) | Historical experiments and sanitized measurement reports |
| [Nelloz-Neural-2.0](Nelloz-Neural-2.0) and [legacy/v1](legacy/v1) | Context experiments and older controller |
| [iPad companion](Nelloz-iPad-Bandtest.swiftpm) | In-app band prototype with its own connection flow |

## Scope and privacy

This is an experimental independent project. Test commands in a disposable document before using them on real work. A different wearer may need a new model. The private release includes personalized weights. Treat them as sensitive. The project excludes raw personal recordings, local pairing material, tokens, machine profiles and system firmware. Some research scripts require original datasets, caches or tools described in the [model catalog](docs/MODELS.md). Third-party licenses remain applicable.
