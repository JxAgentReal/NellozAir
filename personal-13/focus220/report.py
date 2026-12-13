"""Readable benchmark and machine export. No new choices on historical tests."""
from pathlib import Path
import json,csv
out=Path(__file__).resolve().parent
def read(n):return json.loads((out/(n+'.json')).read_text(encoding='utf-8'))
rows={k:read(k) for k in ('transfer','current','within','nodaily','fresh')}
names=dict(zip(rows['transfer']['prior']['per_class'],['Zeigen','Peace','Faust','Hand öffnen','Eins','Zwei','Drei','Kleiner Finger','Ringfinger','Schnipsen','Fingerwackeln','Heranwinken','Wegwinken']))
titles={'transfer':'775 ältere Versuche mit getrennten Sitzungen','current':'31 Prüfgesten für den vollständigen Modellstand','within':'30 spätere Versuche aus dem neuen Plan','fresh':'Alle 100 neuen Versuche vor dem Training','nodaily':'Zusatztest mit zurückgehaltenem Alltagsblock'}
def f(x,n=3):return f'{x:.{n}f}'.replace('.',',')
def pc(x):return f(x*100,2)+' %'
def both(a,b,formatter):return formatter(a)+' → '+formatter(b)
t=['# Nelloz · 100 neue Gesten · 13. Dezember 2026','',
'**Ergebnis.** Auf 775 früheren Versuchen blieb die Erkennung praktisch gleich. Die Perplexity sank leicht. Das nachtrainierte Modell erkannte eine Geste weniger und erzeugte fünf zusätzliche Fehlaktivierungen beim Gestentest. Der Windows-Betrieb blieb unverändert.','',
'## Auswertung','',
'Die Trefferquote zählt Versuche mit der richtigen ersten Auslösung bis 2,125 Sekunden nach dem Signal. Eine verfehlte oder falsche Geste zählt als Fehler. Die Accuracy pro Zeitfenster zeigt, wie oft das Modell der richtigen Klasse vor der Befehlsbestätigung den höchsten Wert gab. Die Perplexity berücksichtigt auch die Stärke der Vorhersage. Kleinere Werte sind besser. Die Angaben beziehen sich auf die im Studio vorgegebenen Bewegungen.','',
'| Test | Modell | Treffer | Trefferquote | Accuracy je EMG-Fenster | Perplexity | mAP | F1 bei Gesten | Falschauslösungen bei Gesten | Falschauslösungen im Alltag |',
'|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for tag in rows:
    for label,v in rows[tag].items():
        name='Vorher' if label=='prior' else 'Neu'
        everyday=v['daily_FP'] if v['daily_seconds'] else '–'
        t.append(f"| {titles[tag]} | {name} | {v['TP']}/{v['TP']+v['FN']} | {pc(v['recall'])} | {pc(v['window_accuracy'])} | {f(v['PPL'])} | {pc(v['mAP'])} | {pc(v['gesture_F1'])} | {v['FP']-v['daily_FP']} | {everyday} |")
t+=['','## Vergleich je Geste','',
'Der Pfeil führt jeweils vom vorherigen zum neuen Stand. Der Vergleich mit 775 Versuchen verwendet zwei getrennte Sitzungen. Beide Varianten wurden dafür mit der gleichen älteren Trainingsbasis bis Runde 80 und den 123 Gesten des ersten Fokusplans trainiert. Nur die neue Variante erhielt zusätzlich die 100 neuen Gesten. Der getrennte Vergleich mit 31 Versuchen prüft die gespeicherten Modelle mit 2.028 bzw. 2.128 Gesten. Beide historischen Prüfsets wurden schon früher ausgewertet.']
for tag in ('transfer','current','within'):
    if tag=='within':t+=['','Die Zusatzvariante für diesen Test lernte nur mit den ersten 70 neuen Versuchen. Die letzten 30 waren für beide Modelle beim Training gesperrt. Alle stammen aus derselben Bandsitzung wie der vorherige Plan.']
    t+=['','### '+titles[tag],'','| Geste | Versuche | Treffer | Trefferquote | Accuracy je EMG-Fenster | Perplexity | AP | Fehlaktivierungen bei Gesten |','|---|---:|---:|---:|---:|---:|---:|---:|']
    a,b=rows[tag].values()
    for k,name in names.items():
        x,y=a['per_class'][k],b['per_class'][k]
        assert x['total']==y['total'] and x['windows']==y['windows']
        if not x['total']:continue
        show=lambda metric,fmt:both(x[metric],y[metric],fmt)
        t.append(f"| {name} | {x['total']} | {show('hit',str)} | {show('hit_rate',pc)} | {show('window_accuracy',pc)} | {show('PPL',f)} | {both(a['AP'][k],b['AP'][k],pc)} | {show('FP_gesture_stream',str)} |")
t+=['','### '+titles['fresh'],'','| Geste | Treffer | Accuracy je EMG-Fenster | Perplexity |','|---|---:|---:|---:|']
for k,v in rows['fresh']['prior']['per_class'].items():
    if v['total']:t.append(f"| {names[k]} | {v['hit']}/{v['total']} | {pc(v['window_accuracy'])} | {f(v['PPL'])} |")
pair=read('paired')['metrics']
b=pair['all']['paired95_delta']
focus=pair['focus5']
def segment(section):
    p,q=section['prior'],section['refit']
    return f"Trefferquote {both(p['hit_rate'],q['hit_rate'],pc)}, Fenster-Accuracy {both(p['window_accuracy'],q['window_accuracy'],pc)}, Perplexity {both(p['PPL'],q['PPL'],f)}."
t+=['','## Was hat sich für die fünf gezielt trainierten Gesten geändert?','',
    'Bei den 314 älteren Versuchen für Zwei, Drei, Ringfinger, Heranwinken und Wegwinken gab es 210 statt 212 Treffer. '+segment(focus),'',
    'Bei den 30 späteren Versuchen im neuen Trainingsblock hat sich die Perplexity für alle fünf Gesten verbessert. Nur beim Wegwinken kam ein zusätzlicher Treffer dazu. Der Test umfasst sechs Versuche pro Geste. Die beiden Datensätze messen den Übertrag innerhalb derselben Sitzung und auf andere Aufnahmen getrennt.']
t+=['','## Aussagekraft und Kontrolle','',
f"Für die 775 Versuche habe ich 10.000-mal jeweils ganze Aufnahmeabschnitte paarweise innerhalb der zwei Prüfsitzungen gezogen. Die 95-%-Intervalle für die Änderung umfassen null. Für die Perplexity reichen sie von {f(b['PPL'][0],4)} bis {f(b['PPL'][1],4)}, für die Trefferquote von {f(100*b['hit_rate'][0],2)} bis {f(100*b['hit_rate'][1],2)} Prozentpunkten. Die Stichprobe erlaubt keine sichere Aussage über neue Tage.",'',
'Der 298,625 Sekunden lange Alltagsblock ist in beiden Tests mit Alltagsdaten derselbe. Im Zusatztest wurden andere Gesten derselben Sitzung zum Lernen verwendet. Fehlaktivierungen aus diesen beiden Tests dürfen nicht addiert werden.','',
'Alle 100 bestätigten Gesten lagen lückenlos auf acht Kanälen mit 2.048 Hz vor. Ein zusätzlicher unbestätigter Ringfinger-Tipp wurde vor der ersten zugehörigen Signalprobe abgeschnitten. Die bisherigen Ausschlüsse, einschließlich des früheren Fehlversuchs bei Stand 114, bleiben bestehen. Die drei neuronalen Netze wurden mit denselben Startwerten, Einstellungen und 18 Epochen neu trainiert. Die anderen Modellbestandteile und Schwellen blieben eingefroren.','',
'Perplexity = exp(Mittelwert von −ln p der vorgegebenen Klasse). Die überlappenden Fenster werden alle 125 ms ausgewertet. Für Accuracy und Perplexity zählen die beschrifteten Gestenfenster mit allen 14 möglichen Ausgaben einschließlich Ruhe. Die AP bezieht auch negative Fenster aus dem Gestentest ein.','',
'[Rohdatenprüfung](manifest.json) · [Datenaufteilung](splits.json) · [Vergleich 775](transfer.json) · [Vergleich 31](current.json) · [Vergleich 30](within.json) · [Robustheit](paired.json) · [Paketwiedergabe](verified.json) · [Tabelle als CSV](Vergleich.csv)']
v=read('verified-probabilities')
t+=['',f"Die Ausgaben der exportierten Netze wurden für {v['ticks']} Zeitfenster und 14 Klassen geprüft. Alle Klassen mit der höchsten Wahrscheinlichkeit stimmten überein. Die maximale Abweichung der Wahrscheinlichkeit war kleiner als 0,000001. [Prüfprotokoll](verified-probabilities.json)"]
(out/'Ergebnisse.md').write_text('\n'.join(t)+'\n',encoding='utf-8')
with open(out/'Vergleich.csv','w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.writer(stream,delimiter=';')
    writer.writerow(['Prüfung','Modell','Geste','Versuche','Treffer','Trefferquote (%)','Fenster','Korrekte Fenster','Fenster-Accuracy (%)','Perplexity','AP (%)','Fehlaktivierungen im Gestentest'])
    for tag in rows:
        for label,v in rows[tag].items():
            for k,c in v['per_class'].items():
                if c['total']:writer.writerow([tag,label,names[k],c['total'],c['hit'],f(100*c['hit_rate'],5),c['windows'],c['correct_windows'],f(100*c['window_accuracy'],5),f(c['PPL'],6),f(100*v['AP'][k],5),c['FP_gesture_stream']])
