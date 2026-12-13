from pathlib import Path
import json
out=Path(__file__).resolve().parent
load=lambda tag:json.loads((out/(tag+'.json')).read_text())
d=load('transfer')
names=dict(zip(d['prior']['AP'],['Zeigen','Peace','Faust','Hand öffnen','Eins','Zwei','Drei','Kleiner Finger','Ringfinger','Schnipsen','Fingerwackeln','Heranwinken','Wegwinken']))
def f(v):return f'{v:.2f}'.replace('.',',')
def perc(v):return f(v*100)+' %'
def hits(a):return f"{a['hit']}/{a['total']}"
t=['# Nelloz · Auswertung vom 13. Dezember 2026','',
'**119 von 120 Gesten aus dem Plan und 4 bestätigte Gesten vom ersten Anlauf.** Den Ringfinger-Tipp am Ende des Blocks 112–114 habe ich vor der ersten zugehörigen Signalprobe abgeschnitten. Auch der unbestätigte Tipp vom abgebrochenen ersten Anlauf ist ausgeschlossen. Die beiden Rohdateien sind unverändert. Kein verwerteter Abschnitt enthält Paketlücken oder übersteuerte Messwerte. Die Gestenbezeichnungen stammen aus den Anweisungen des Studios.','',
'## Vor dem Nachtraining auf den neuen Aufnahmen','',
'| Geste | Treffer | Fehlaktivierungen | Perplexity |','|---|---:|---:|---:|']
r=load('fresh')['prior']
for k,v in r['per_class'].items():
    if v['total']: t.append(f"| {names[k]} | {hits(v)} | {v['FP']} | {f(r['per_class_ppl'][k])} |")
t+=['','## Vergleich auf zurückgehaltenen Daten','',
'**Bisher** verwendet Personal96. **Nachtrainiert** verwendet drei neu trainierte neuronale Netze mit den bisherigen Einstellungen und unveränderten übrigen Komponenten. **Kalibriert** verwendet dieselben Netze mit auf älteren Entwicklungsrunden gewählten Gewichten und veränderter Bestätigung. Für jedes Prüfset wurde das Training separat durchgeführt. Der Vergleich mit 775 Versuchen verwendet den früheren Trainingsstand bis Runde 80. Für den gespeicherten Stand haben die drei neuronalen Netze mit 2.028 Gesten trainiert. Die übrigen Modellteile blieben unverändert. Keine Änderung der Windows-Steuerung.','',
'| Prüfung | Modell | Treffer | Fehlaktivierungen bei Gesten | F1 | mAP | Perplexity | Fehlaktivierungen Alltag |','|---|---|---:|---:|---:|---:|---:|---:|']
for tag,tagname in [('transfer','775 frühere Versuche'),('current','31 Prüfgesten'),('within','49 spätere Gesten heute'),('nodaily','Prüfgesten + Alltag separat'),('strict_transfer','775 mit strenger Bestätigung'),('strict_nodaily','Prüfgesten + Alltag streng')]:
    for k,v in load(tag).items():
        name={'prior':'Bisher','refit':'Nachtrainiert','calibrated':'Kalibriert'}[k]
        fp=v['daily_FP'] if v['daily_seconds'] else '–'
        t.append(f"| {tagname} | {name} | {v['TP']}/{v['TP']+v['FN']} | {v['FP']-v['daily_FP']} | {perc(v['gesture_F1'])} | {perc(v['mAP'])} | {f(v['PPL'])} | {fp} |")
t+=['','Der F1-Wert bezieht sich auf erkannte Ereignisse in den Gestenaufnahmen. Die Perplexity misst die Wahrscheinlichkeiten für die vorgegebenen Gesten in überlappenden EMG-Zeitfenstern. Niedriger ist besser. Die mittlere AP bewertet die Rangfolge der Klassenscores vor der Befehlsbestätigung.','',
'Die 775 und 31 Prüfgesten stammen jeweils aus getrennten Sitzungen und wurden früher schon ausgewertet. Das sind historische Vergleiche. Der heutige Vergleich nutzt 74 frühere Gesten zum Lernen und 49 spätere Gesten aus derselben Sitzung zur Prüfung. Er umfasst nur die dort noch vertretenen Klassen. Der Alltagsblock ist immer dieselbe Aufnahme von 298,625 Sekunden. Beim separaten Alltagstest wurden andere Gesten aus dieser Sitzung zum Training verwendet. Die Alltagszahlen dürfen nicht addiert werden.','',
'## Ergebnisse pro Geste für die 775 Versuche','',
'| Geste | Treffer vorher | Treffer neu | AP vorher | AP neu | Perplexity vorher | Perplexity neu |','|---|---:|---:|---:|---:|---:|---:|']
for k,name in names.items():
    a,b=d['prior'],d['refit']
    t.append(f"| {name} | {hits(a['per_class'][k])} | {hits(b['per_class'][k])} | {perc(a['AP'][k])} | {perc(b['AP'][k])} | {f(a['per_class_ppl'][k])} | {f(b['per_class_ppl'][k])} |")
t+=['','## Spätere 49 Versuche am selben Tag','','| Geste | Treffer vorher | Treffer neu |','|---|---:|---:|']
within=load('within')
for k,name in names.items():
    a,b=within['prior']['per_class'][k],within['refit']['per_class'][k]
    if a['total']: t.append('| '+name+' | '+hits(a)+' | '+hits(b)+' |')
t+=['','[Ausschlüsse und Rohdatenprüfungen](manifest.json) · [Datenaufteilung](splits.json) · [Vergleich](transfer.json) · [Auswertung der neuen Aufnahmen](fresh.json) · [Vergleich innerhalb der Sitzung](within.json) · [Paketwiedergabe](verified.json) · [Streuung nach Aufnahmesegment](paired.json)']
(out/'Ergebnisse.md').write_text('\n'.join(t)+'\n',encoding='utf-8')

