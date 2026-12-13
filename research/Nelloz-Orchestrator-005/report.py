"""Generate the compact German benchmark and machine-readable ledger."""
import json,hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
def read(name):return json.loads((base/(name+'.json')).read_text(encoding="utf8"))
def pct(x):return f'{100*x:.2f} %'.replace('.',',')
cv=read('leave_one_round_out')
chrono=read('chronological')
steps=read('prefix_curve')
audit=read('audit')
cause=read('sanity_checks')['leave_one_round_out']
primary=cv['EMG_personal']
win=primary['known_window']
events=primary['events']
later=chrono['EMG_personal']
names=['Zeigen','Peace','Faust','Hand öffnen','Eins','Zwei','Drei','Kleiner Finger','Ringfinger','Schnipsen','Finger wackeln','Heranwinken','Wegwinken']
def points(m):
    return [m['TP'],m['FP'],m['FN']]
lines=['# Nelloz · Persönliche Gesten im Studio','',
       '## Stand nach zehn abgeschlossenen Trainingsrunden','',
       'Alle 13 Gesten wurden zehnmal bestätigt. Dazu kommen zehn Alltagsabschnitte von je 15 Sekunden. Die Nachholversuche für Faust in Runde 4 und Schnipsen in Runde 9 bleiben bei der ursprünglichen Runde. Die beiden fehlerhaften Abschnitte und verworfene Aufnahmen gehen nicht in die Wertung ein.',
       '',
       'Das Studio zeigte Runde 11 als nächste Runde. Alle Aufnahmen stammen aus derselben Bandsitzung am rechten Handgelenk. Es gibt noch keine bestätigte getrennte Prüfsitzung. Der Test misst die Wiederholbarkeit innerhalb dieser Sitzung.',
       '',
       '## Erkennung im laufenden Signal','',
       'Für jede Runde wurde die persönliche Kalibrierung aus den jeweils neun anderen Runden berechnet. Das Modell sieht im laufenden Signal nur bisherige Messungen. Die Auswertung nutzt die bestätigten Aufforderungen des Studios. Exakte manuelle Anfangs- und Endmarken fehlen.',
       '',
       '| Verfahren | mAP | Treffer | Fehlalarme | Verpasst | Ereignis-F1 | Richtige Zuordnung mit Zeitfenster |',
       '|---|---:|---:|---:|---:|---:|---:|']
for k,label in [('L','Nelloz L ohne Anpassung'),('L_personal','L mit persönlichem linearem Modell'),('EMG_personal','Persönliches EMG-Modell')]:
    m=cv[k];e=m['events']
    lines.append(f'| {label} | {pct(m["mAP"])} | {e["TP"]} | {e["FP"]} | {e["FN"]} | {pct(e["F1"])} | {m["known_window"]["correct"]}/130 |')
lines+=['',
        'Die mAP mittelt die Average Precision der 13 Klassen über alle ausgewerteten 64-ms-Fenster. Als positiv gilt ein Bereich von 250 bis 1.100 ms nach dem hohen Ton. Das ist eine Näherung. Bei einem schnellen Tipp und einer gehaltenen Faust weichen die tatsächlichen Bewegungszeiten unterschiedlich stark davon ab. Die Werte sind deshalb nicht direkt mit den früheren emg2pose-Benchmarks vergleichbar.',
        '',
        'Für die Ereigniswertung zählt pro Aufforderung höchstens eine passende Erkennung in den ersten 1,8 Sekunden. Die Modelle verwenden feste Entscheidungsregeln. Der lineare Ansatz blieb mit der gewählten Schwelle bei allen Zielgesten stumm.',
        '',
        f'Das persönliche EMG-Modell fand {pct(events["recall"])} der Aufforderungen. {pct(events["precision"])} seiner Auslösungen trafen eine passende Aufforderung. Von {events["FP"]} Fehlalarmen lagen {cause["between_prompts"]} zwischen den Gesten, {cause["other_gesture_in_prompt"]} waren andere Gesten im Aufforderungsfenster, {cause["repeat_in_prompt"]} war eine Wiederholung und {cause["ordinary_activity"]} lagen in den 150 Sekunden Alltag. Das sind Auslösungen im Offline-Test. Es wurden keine Windows-Befehle gesendet.',
        '',
        '## Einzelne Gesten beim persönlichen EMG-Modell','',
        '| Geste | Richtig mit Zeitfenster | Im Datenstrom gefunden | Fehlalarme | AP im Datenstrom |',
        '|---|---:|---:|---:|---:|']
for j,(key,m) in enumerate(primary['per_class'].items()):
    lines.append(f'| {names[j]} | {win["correct_per_class"][key]}/10 | {m["TP"]}/10 | {m["FP"]} | {pct(m["AP"])} |')
lines+=['',
        'Bei vorgegebenem Zeitfenster steht bereits fest, dass eine der 13 Gesten stattfindet. Pro Fenster gewinnt die Klasse mit dem höchsten mittleren Wert. Dieser einfachere Test erreicht 117 von 130 richtigen Zuordnungen. Bei „Zwei“ wurden zwei Versuche als „Drei“, einer als „Eins“ und einer als „Wegwinken“ eingeordnet.',
        '',
        '## Wie viel helfen weitere Runden?','',
        'Für diesen zweiten Vergleich bleiben die Runden 9 und 10 gemeinsam zurückgehalten. Für alle vier Messpunkte gelten dieselben Einstellungen und dieselben 26 Aufforderungen. Diese Auswertung beschreibt den Verlauf innerhalb einer Sitzung. Sie wurde nicht zur Wahl von Schwellen verwendet.',
        '',
        '| Erste Trainingsrunden | mAP im Datenstrom | Richtig mit Zeitfenster | Ereignistreffer | Fehlalarme |',
        '|---:|---:|---:|---:|---:|']
for row in steps:
    lines.append(f'| {len(row["training_rounds"])} | {pct(row["mAP"])} | {row["known_window_correct"]}/26 | {row["events"]["TP"]}/26 | {row["events"]["FP"]} |')
lines+=['',
       'Die nächste aussagekräftige Kontrolle ist eine eigene Prüfsitzung mit neu angelegtem Band. Besonders hilfreich sind weitere natürliche Alltagsbewegungen und die Unterscheidung von „Zwei“, „Eins“ und „Drei“. Die installierte Steuerung ist unverändert.',
       '',
       '[Protokoll](protocol.json) · [Datenprüfung](audit.json) · [Alle Runden](leave_one_round_out.json) · [Spätere Runden](chronological.json) · [Lernkurve](prefix_curve.json) · [Kontrollprüfungen](sanity_checks.json) · [Einzelereignisse](leave_one_round_out_EMG_personal_onsets.json)']
(base/'Benchmark.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
summary=dict(rounds=10,distinct_sessions=audit['distinct_sessions'],confirmed_gestures=130,negative_s=150,
             manual_markers=audit['manual_markers'],test_on_new_session=None,changes_to_production=False,
             personal_leave_one_round_out=primary,personal_chronological=later,training_curve=steps,errors=cause,
             limitations=['same recording session','prompt timing proxy','known windows and streaming evaluated separately'],
             scripts_in_order=['source.py','benchmark.py','audit.py','report.py'])
(base/'report.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
print(lines[0],primary['mAP'],win['accuracy'])
