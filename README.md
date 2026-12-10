# NellozAir

NellozAir verwendet ein bereits autorisiertes Meta Neural Band für Zeiger, Klicks, Scrollen und Handschrift unter Windows. Der Terminalbefehl lädt den Quellcode auf jedes Gerät mit Git. Die verfügbaren Funktionen hängen vom Betriebssystem ab.

## Im Terminal herunterladen

Das Repository ist privat. Melde dich auf einem neuen Gerät mit dem freigeschalteten GitHub-Konto an. Mit GitHub CLI geht das so. Wenn Git bereits beim richtigen Konto angemeldet ist, genügt der Clone-Befehl.

```sh
gh auth login --hostname github.com --git-protocol https
gh auth setup-git
git clone https://github.com/JxAgentReal/NellozAir.git
cd NellozAir
```

| Plattform | Stand |
| --- | --- |
| Windows 11 | Zeiger, Mausrad, Tasten und Handschrift. Nelloz greift über WSL 2 auf das Band zu. |
| Desktop-Linux | Native BlueZ-Banddiagnose mit JSON-Ereignissen. Die Desktopsteuerung ist Windows-spezifisch. |
| macOS und Android | Quellcode im Terminal herunterladbar. Für diese Plattformen enthält das Repository noch keine native NellozAir-App. |

## Windows einrichten

Benötigt werden Python 3.11 oder neuer, WSL 2, eine Linux-Distribution mit BlueZ und Bun sowie ein Bluetooth-Adapter, den Windows per [usbipd-win](https://learn.microsoft.com/windows/wsl/connect-usb) an WSL durchreichen kann. Ermittle mit `wsl -l -v` die Distribution und mit `usbipd list` den Adapter. Der Linux-Benutzer braucht seine bereits autorisierte Kinesis-Bandidentität. Halte die Kopplungsdatei auf jedem Gerät privat.

```powershell
.\nellozair.cmd setup
.\nellozair.cmd doctor --distro Ubuntu --user DEIN_WSL_BENUTZER --usb VID:PID
.\nellozair.cmd run --distro Ubuntu --user DEIN_WSL_BENUTZER --usb VID:PID
```

Ersetze Distribution, Benutzer und VID:PID durch die Werte deines Geräts. Wenn der Adapter bereits in WSL bereitsteht, kannst du `--usb` weglassen. `doctor --writing` prüft zusätzlich den Handschriftkanal, ohne Eingaben an Windows zu senden. `setup-lfm` installiert optional die lokale LFM3-Korrektur für Windows x64. Mit `--firmware` kannst du den Gerätefirmware-Ordner deines Bluetooth-Adapters angeben, falls der Kernel ihn benötigt.

## Linux-Diagnose

Installiere BlueZ und Bun und starte den Bluetooth-Dienst. Verwende den Linux-Benutzer mit der bereits autorisierten Bandidentität. Bei mehreren gespeicherten Bändern kannst du `--address=AA:BB:CC:DD:EE:FF` ergänzen.

```sh
./nellozair doctor --seconds=14
```

## Bandtaste und Installation

Drei Sekunden auf der Bandtaste aktivieren mit Metas Firmware den Bluetooth-Kopplungsmodus. Windows Swift Pair kann einen Kopplungshinweis anzeigen. Android Fast Pair kann zu einer Begleit-App führen, wenn diese für das Zubehörmodell hinterlegt ist. Beide Funktionen hängen vom Zubehör und vom jeweiligen Betriebssystem ab. NellozAir verteilt das Projekt über GitHub und setzt keine geänderte Bandfirmware voraus. [Meta-Bandanleitung](https://www.ray-ban.com/germany/c/frequently-asked-questions-meta-ray-ban-display) · [Microsoft Swift Pair](https://learn.microsoft.com/en-us/windows-hardware/design/component-guidelines/bluetooth-swift-pair) · [Google Fast Pair für Begleit-Apps](https://developers.google.com/nearby/fast-pair/companion-apps)

## Bedienung mit Mudra-Link-Mausgesten

| Aktion | Eingabe |
|---|---|
| Zeiger bewegen | Finger locker lassen, Ellenbogen ruhig halten und den Unterarm bewegen. |
| Linksklick | Daumen und Zeigefinger mit der Handfläche nach unten kurz zusammenführen. |
| Halten und ziehen | Daumen und Zeigefinger mit normaler Handstellung zusammenhalten und den Unterarm bewegen. Zum Ablegen die Finger lösen. |
| Rechtsklick | Handfläche nach oben drehen und Daumen und Zeigefinger kurz zusammenführen. |
| Scrollen | Mit dem Daumen am Zeigefinger hoch oder runter streichen. Alternativ die Handfläche nach oben drehen, Daumen und Zeigefinger zusammenhalten und den Unterarm hoch oder runter bewegen. Der Drei-Finger-Griff unterstützt weiterhin dieselbe Armbewegung. |
| Enter | Mittelfinger und Daumen ohne Zeigefinger gut eine Sekunde zusammenhalten. Enter löst einmal pro Kontakt aus. |
| Optionen | Daumen und Zeigefinger etwa zwei Drittel einer Sekunde ruhig zusammenhalten. Das Kontextmenü der aktiven App erscheint. |
| Schreiben | Ein editierbares Feld fokussieren und schreiben. Sobald ein Wort erkannt wird, ruht die Maussteuerung bis zur Schreibpause. Nelloz setzt das ganze Wort mit einem Leerzeichen ein. |
| Pause und Fortsetzen | `Alt+S` schaltet Maus und Handschrift gemeinsam um. |
| Beenden | `Strg+C` im Nelloz-Terminal. |

Die feste Empfindlichkeit richtet sich nach der Bildschirmbreite. Auf einem Bildschirm mit 2.880 Pixeln Breite startet Nelloz bei 32 Pixeln pro Grad Unterarmbewegung. `+` und `-` stellen den Wert im laufenden Terminal nach. Der Filter glättet kleine Schwankungen, folgt schnellen Armbewegungen zügiger und dämpft das kurze Zittern beim Tippen. `--gain` setzt den Anfangswert. `--cursor-size 56` vergrößert den Zeiger. `--mouse-only` startet ausschließlich die Maussteuerung und braucht die Python-Zusatzpakete aus `setup` nicht.

`Y` schaltet im laufenden Terminal die vertikale Zeigerrichtung um. `--invert-y` startet mit invertierter Y-Achse.

`V` im laufenden Terminal startet die Zeigerkalibrierung. Mit **Strg+Alt+V** führt Nelloz auch im Hintergrund per Sprache durch dieselben vier Stellungen. Berühre für jede Messung kurz Daumen und Mittelfinger, lass los und halte den Unterarm eine Sekunde ruhig. `Alt+S` bricht ab und pausiert Nelloz. Der Hintergrundstart und der manuelle Start auf diesem Laptop nutzen dieselbe Datei `zeigerprofil.json`. Beim portablen Start lässt sich der Pfad mit `--pointer-profile` angeben.

Zeiger, Ziehen und kurzer Rechtsklick orientieren sich am Mudra-Link-Mausmodus. Der Rechtsklick sendet beim Loslassen einen rechten Tastendruck und eine rechte Tastenfreigabe an Windows. [Zeigerführung](https://support.mudra-band.com/hc/en-us/articles/26285590682781-Correct-Hand-Position-and-Movement-To-Control-The-Pointer-with-Mudra-Link) · [Ziehen](https://support.mudra-band.com/hc/en-us/articles/26285790151837-How-to-Perform-the-Pinch-and-Hold-Gesture) · [Rechtsklick](https://support.mudra-band.com/hc/en-us/articles/28039559493149-How-to-perform-the-Reverse-Tap-Gesture) · [Windows-Mausereignisse](https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-mouseinput)

Meldet das Band beim Drei-Finger-Griff nur einen Fingerkontakt, starte mit **Strg+Alt+R** die gesprochene Mausrad-Kalibrierung. Nelloz misst die lockere Hand, beide einzelnen Kontakte und den Kontakt mit allen drei Fingern. Stelle die angesagte Haltung ein und drücke erneut **Strg+Alt+R**, um zu messen. `Alt+S` bricht ab und pausiert die Eingabe. Das Profil speichert nur Merkmale der Muskelaktivität. Hintergrund und manueller Start auf diesem Laptop verwenden dieselbe Datei `scrollprofil.json`. Beim portablen Start setzt `--scroll-profile` den Pfad.

## Tasten und Spielsteuerung

**Strg+Alt+K** oder ein vom Band erkannter Daumen-Doppeltipp wechselt zwischen der Gesten-Tastatur und Maus plus Handschrift. Der Modus startet auf Enter. Ein Daumenwisch links wählt die Leertaste, ein Wisch rechts die Rücktaste. Weitere Wische wählen Tab, Escape, Entfernen, Pfeile, Funktionstasten und Tasten für Kürzel. Kurz Daumen und Zeigefinger zusammenführen, um die gewählte Taste zu drücken. Kurz Daumen und Mittelfinger zusammenführen, um zu Enter zurückzukehren und vorgemerkte Modifizierer zu löschen. Die Taste wird im Terminal angezeigt und im Hintergrund per Windows-Sprachausgabe angesagt. Beim manuellen Start aktiviert `--speak-keys` die Ansagen ebenfalls.

Im Tastaturmodus öffnet ein Mittelfinger-Doppeltipp **Bearbeiten**. Die Auswahl startet auf Rückgängig. Ein Wisch nach links wählt Kopieren, ein Wisch nach unten Einfügen. Die Seite enthält außerdem Wiederholen, Ausschneiden, Alles auswählen, Suchen und Speichern.

Von **Bearbeiten** aus wählst du mit einem Daumenwisch nach unten und dann nach links **Textnavigation**. Der Zeigefingertipp öffnet die Seite für Sprünge und Auswahlen nach Wort, Zeile und Dokument. Ein Mittelfingertipp kehrt zu Enter zurück.

**Strg+Alt+G** schaltet die Spielsteuerung ein oder aus. In der Maussteuerung öffnet auch die Daumenfolge runter, hoch, runter den Spielmodus. Halte den Unterarm zur Kalibrierung kurz in deiner Neutralposition. Halte Daumen und Mittelfinger zusammen und neige den Unterarm für W, A, S und D, auch diagonal. Sobald dieselbe Richtung 200 ms erkannt wurde, bleibt sie aktiv und die Maus wird zum Zielen frei. Löse den Kontakt zum Anhalten. Für eine andere Laufrichtung löse den Kontakt kurz und wähle die neue Richtung beim nächsten Griff. Zeigefinger-Klicks funktionieren auch im Spielmodus. Fensterwechsel, Pause und unterbrochene Banddaten lösen gehaltene Tasten. Die Unterstützung der gesendeten Windows-Eingaben hängt vom Spiel ab. `--game-gain` passt die Empfindlichkeit an.

Im Spielmodus senden Daumenwische nach oben, unten, links und rechts standardmäßig Leertaste, C, R und E. Die Datei `spielbelegung.json` neben den lokalen Startskripten kann jede Richtung auf eine andere Einzeltaste legen. Beim portablen Start setzt `--game-bindings` den Pfad. Fehlende Einträge übernehmen die Standardtaste. `null` blendet die Richtung aus.

```json
{"up": "Space", "down": "LeftCtrl", "left": "R", "right": "E"}
```

## Kopieren und einfügen

Starte Nelloz mit einer Profildatei für die ganze Hand. Solange das Profil fehlt, bleiben Maus und Handschrift nutzbar. Drücke im aktiven Nelloz-Terminal `K` und folge den Anweisungen für lockere Hand, geschlossene Faust und bewusst geöffnete Hand.

```powershell
.\nelloz.cmd run @bandArgs --fist-profile .\faustprofil.json
```

Wähle ein Element aus und schließe alle Finger zur Faust. Nelloz sendet `Strg+C`, wenn die aktive Anwendung die Auswahl über Windows meldet. Sobald die App die Kopie in der Zwischenablage bestätigt, kannst du am Ziel die Hand bewusst öffnen. Nelloz sendet dort einmal `Strg+V`. Bilder kannst du über die Kopieroption der jeweiligen App im Kontextmenü kopieren, wenn die App sie anbietet.

## Schnelle lokale Handschriftkorrektur

`setup-lfm` installiert Liquid AIs LFM3-1.7B QAD Q4_0 und llama.cpp lokal unter `.lfm`. Der Download umfasst rund 1,08 GB. Nelloz aktiviert das Modell beim Start, sobald beide Dateien verfügbar sind. Der Modellprozess hört nur auf der lokalen Loopback-Adresse. [LFM3-Modell](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)

Das Band liefert mehrere mögliche Buchstaben. Nelloz sammelt kurze, unsichere Wortstücke vor der Ausgabe. Das Wörterbuch prüft zusammen mit LFM3, ob ein Wort daraus wird. So kann aus `1sa b el` oder `i s a b a l` im passenden Kontext `Isabel` werden. Erkannte Satzzeichen im selben Wort werden direkt angehängt. Am bestätigten Wortende wartet die Ausgabe höchstens 150 ms auf die laufende Korrektur. Danach übernimmt die lokale Erkennung. `--word-pause` ändert die standardmäßig 0,52 Sekunden lange Pause bis zum Wortende. Unsichere Wortstücke werden bis zu 1,05 Sekunden nach dem letzten Buchstaben gesammelt. `nelloz.cmd lfm-check` prüft das Modell mit deutschen und englischen Testwörtern.

## Handflächenstellung kalibrieren

Wenn das Band je nach Sitz die umgedrehte Handfläche schlecht erkennt, kannst du beide Stellungen neu messen. Es genügen jeweils zwei ruhige Sekunden mit waagerechtem Unterarm.

```powershell
.\nelloz.cmd calibrate @bandArgs --profile .\bandprofil.json
.\nelloz.cmd run @bandArgs --profile .\bandprofil.json
```

## Auf einem anderen Windows-PC

Voraussetzungen sind Windows 11, Python ab 3.11 mit dem Windows-Launcher `py`, WSL 2 mit BlueZ und Bun sowie ein Bluetooth-Adapter, den Windows mit [usbipd-win](https://learn.microsoft.com/windows/wsl/connect-usb) an WSL durchreichen kann. Falls der Adapter noch nicht freigegeben ist, meldet `doctor` den passenden `usbipd bind`-Befehl. Die Freigabe erfolgt einmalig als Administrator.

Die lokale, bereits autorisierte Kinesis-Bandidentität muss im WSL-Benutzerkonto vorhanden sein. Zugangsdaten und Sensormitschnitte sind privat und liegen außerhalb des Pakets. Distribution, WSL-Benutzer und USB-Adapter lassen sich mit `--distro`, `--user` und `--usb` auswählen. Falls mehrere Bänder eingerichtet sind, wähle das gewünschte mit `--address`. Ist der Adapter bereits mit BlueZ in WSL verbunden, kann `--usb` entfallen. `--direct` aktiviert für das bisherige Band optional den direkten L2CAP-Verbindungsweg.

## Erkennung und Prüfstand

- Die Zeigerbewegung wird relativ aus der Ausrichtung des Unterarms berechnet. Eine reine Verschiebung bei exakt gleichbleibendem Winkel ist aus diesem Strom nicht zuverlässig messbar.
- Nelloz liest die Ausgabe des Handschriftmodells auf der Meta-Band-Firmware. Die unterstützte Zeichentabelle enthält die lateinischen ASCII-Buchstaben. Deutsche Umlaute und ß kann die lokale Deutsch-Englisch-Wortprüfung bei einem passenden Wort ergänzen. Das Modell wird mit der auf dem Band vorhandenen Firmware ausgewählt. [Meta-Handschrift](https://www.meta.com/help/ai-glasses/1809764829519902/) · [Handschriftzugriff in Air Gestures](https://band.896.ro/news/air-gestures-0-9-31/)
- Die Tests decken unter anderem freie Zeigerbewegung, Links- und Rechtsklick, Ziehen, Scrollen, Verbindungsabbruch und Wortgrenzen ab. Die Live-Genauigkeit bei Tisch- und Luftschrift sowie die Zielgenauigkeit des Zeigers müssen am getragenen Band gemessen werden.

```powershell
py -3 -B -m unittest discover -s tests -v
```

Die Bluetooth-Anbindung basiert auf der vorhandenen Kinesis-Portierung. Ihre Lizenz steht in `bridge/LICENSE-KINESIS`.
