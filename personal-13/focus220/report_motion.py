"""Final research report and long-form per-class CSV. Earlier paired trial remains unchanged."""
import csv,json,hashlib
from pathlib import Path
src=Path(__file__).resolve().parent
out=src/'motion'
def load(rel):return json.loads((src/rel).read_text(encoding='utf-8'))
def num(v,n=3):return f'{v:.{n}f}'.replace('.',',')
def perc(v):return num(v*100,2)+' %'
def pair(a,b,f):return f(a)+' → '+f(b)
tags={'transfer':'775 frühere Versuche','current':'31 Prüfgesten','within':'30 spätere Versuche','nodaily':'Zusätzlicher Alltagstest'}
names=dict(zip(load('transfer.json')['prior']['per_class'],['Zeigen','Peace','Faust','Hand öffnen','Eins','Zwei','Drei','Kleiner Finger','Ringfinger','Schnipsen','Fingerwackeln','Heranwinken','Wegwinken']))
data={}
for t in tags:
    d=load(t+'.json')
    data[t]={'Vorgänger':d['prior'],'Nachtraining':d['refit'],'Bewegungsmodul':load('motion/'+t+'-confirm.json'),'Kalibriert':load('motion/'+t+'-final.json')}
    assert max(data[t]['Kalibriert']['per_class_ppl'].values())<3.5
s=['# Nelloz · Gestenerkennung nach 100 weiteren Versuchen','',
'**Alle 13 Gesten erreichen im großen historischen Vergleich eine Perplexity unter 3,5.** Der höchste Wert ist 3,032 beim Ringfinger. Der kalibrierte Klassifikator erkennt die Gesten in einzelnen EMG-Fenstern besser. Bei den vollständig ausgelösten Befehlen liegt er praktisch gleichauf mit seinem Vorgänger. Die Windows-Steuerung blieb unverändert.','',
'## Versuchsreihe','',
'| Test | Variante | Perplexity | Maximum | Fenster-Accuracy | Treffer | Trefferquote | F1 | mAP | Fehlaktivierungen Gesten / Alltag |',
'|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for tag,tests in data.items():
    for method,v in tests.items():
        daily=str(v['daily_FP']) if v['daily_seconds'] else '–'
        s.append(f"| {tags[tag]} | {method} | {num(v['PPL'])} | {num(max(v['per_class_ppl'].values()))} | {perc(v['window_accuracy'])} | {v['TP']}/{v['TP']+v['FN']} | {perc(v['recall'])} | {perc(v['gesture_F1'])} | {perc(v['mAP'])} | {v['FP']-v['daily_FP']} / {daily} |")
s+=['','## Ergebnisse je Geste','',
'Die Pfeile führen vom Modell vor den 100 neuen Aufnahmen zur kalibrierten Variante. Die Fenster-Accuracy bewertet jeweils die wahrscheinlichste Klasse vor der Befehlsbestätigung. Die Trefferquote zeigt, bei wie vielen vorgegebenen Bewegungen im Replay der richtige Befehl ausgegeben wurde. Fehlende und falsche Auslösungen sind dabei Fehler. Der F1-Wert berücksichtigt auch Fehlaktivierungen und bezieht sich auf den Gestentest.','']
for tag in ['transfer','current','within']:
    a,b=data[tag]['Vorgänger'],data[tag]['Kalibriert']
    s+=['### '+tags[tag],'','| Geste | n | Perplexity | Fenster-Accuracy | Treffer | Trefferquote | AP | Fehlaktivierungen bei Gesten |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,name in names.items():
        x,y=a['per_class'][k],b['per_class'][k]
        if not x['total']:continue
        show=lambda metric,f:pair(x[metric],y[metric],f)
        s.append(f"| {name} | {x['total']} | {show('PPL',num)} | {show('window_accuracy',perc)} | {show('hit',str)} | {show('hit_rate',perc)} | {pair(a['AP'][k],b['AP'][k],perc)} | {show('FP_gesture_stream',str)} |")
    s+=['']
s+=['## Einordnung','',
'Für die fünf trainierten Gesten gemeinsam sank die Perplexity im großen Vergleich von 4,352 auf 2,351. Die Fenster-Accuracy stieg von 56,14 % auf 74,74 %. Die Trefferzahl fiel von 212 auf 211 von 314. Für die Bedienung bleibt die zuverlässige Bestätigung besonders bei den Winkbewegungen und Ringfinger-Tipps wichtig.','',
'Die Bewegungserkennung vor der letzten Kalibrierung erreichte 643 von 775 Treffern bei 52 zusätzlichen oder falschen Auslösungen in den Gestenaufnahmen. Die Kalibrierung verbessert die Perplexity weiter und erreicht 640 Treffer bei 53 zusätzlichen oder falschen Auslösungen. Im Alltagsblock blieb es bei zwei Fehlaktivierungen. Die Perplexity für Ruhe im Alltagsblock stieg von 1,110 auf 1,606. Es gibt keinen Beleg dafür, dass die Steuerung im Alltag zuverlässiger geworden ist.','',
'## Messverfahren und Grenzen','',
'- Der Trainingsplan lieferte 20 bestätigte Gesten je Zielklasse. Alle 100 Aufnahmen waren lückenlos und ohne Übersteuerung. Der unbestätigte zusätzliche Ringfinger-Tipp und der bereits früher gemeldete Fehlversuch wurden ausgeschlossen.','- Die neue Variante kombiniert drei neu trainierte neuronale Netze mit einem vierten Netz für den Bewegungsverlauf. Sie gewichtet Änderungen der Muskelaktivität über mehrere Zeitfenster und passt die Wahrscheinlichkeiten je Klasse anhand der 65 Entwicklungsversuche an. Die Bestätigung arbeitet mit einem getrennten Signal für den Auslösezeitpunkt.','- Die Perplexity ist exp des mittleren negativen natürlichen Logarithmus der Wahrscheinlichkeit der vorgegebenen Klasse. Alle 14 Ausgaben einschließlich Ruhe bleiben im Nenner. Die Hauptwerte nutzen vorgegebene Gestenfenster, 0,68 bis 1,81 Sekunden nach dem Signal. Für die Trefferquote zählt die erste Auslösung bis 2,125 Sekunden nach dem Signal. Beide Verfahren verwenden die Anweisungen des Studios als Referenz.','- Der Vergleich auf 775 Versuchen verwendet gesonderte Modelle mit 1.253 bzw. 1.353 Trainingsgesten. Die früheren Prüfaufnahmen waren für deren Training und Kalibrierung gesperrt. Die vollständigen Modelle mit 2.028 bzw. 2.128 Trainingsgesten wurden auf 31 zurückgehaltenen Prüfgesten verglichen. Beides sind bereits früher betrachtete historische Tests.','- Die Zusatzprüfung auf 30 Versuchen verwendet nur die ersten 70 neuen Bewegungen zum Nachtraining. Die letzten sechs Versuche jeder trainierten Klasse bilden den Test. Alle wurden in derselben Bandsitzung aufgenommen. Der Vergleich prüft keine Übertragbarkeit auf andere Tage.','- Die Alltagswerte verwenden denselben zurückgehaltenen Block von 298,625 Sekunden in zwei Trainingskonfigurationen. Im Zusatztest stammen weitere Gesten im Training aus der Sitzung des Alltagsblocks. Die Fehlaktivierungen beider Vergleiche dürfen nicht addiert werden.','- In 10.000 paarweisen Ziehungen ganzer Aufnahmeabschnitte innerhalb der zwei historischen Prüfsitzungen lag das 95-%-Intervall der Perplexity-Änderung bei −1,423 bis −0,880. Für die Trefferquote lag es bei −1,43 bis +1,16 Prozentpunkten. Die Stichprobe erlaubt keine Hochrechnung auf neue Personen.','- Die gespeicherte Variante hat bei der Paketwiedergabe alle 1.246 Fenster und die Ereignisliste reproduziert. Die maximale Wahrscheinlichkeitsabweichung betrug weniger als 0,000001. Die Berechnung dauerte im Median 23 ms pro Auswertung. Das ist keine Messung der gesamten Bluetooth- oder Bedienlatenz.','',
'## Dateien','',
'[Tabelle](Benchmark.csv) · [Rohdatenprüfung](../manifest.json) · [Prüfaufteilung](../ppl/splits.json) · [Vergleich 775](transfer-final.json) · [Vergleich 31](current-final.json) · [Vergleich 30](within-final.json) · [Paarweise Auswertung](paired.json) · [Paketprüfung](verified-final.json) · [Modellleser](../calibrated_stream.py)']
(out/'Benchmark.md').write_text('\n'.join(s)+'\n',encoding='utf-8')
with open(out/'Benchmark.csv','w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.writer(stream,delimiter=';')
    writer.writerow(['Test','Variante','Geste','Versuche','Treffer','Trefferquote (%)','Fenster','Korrekt','Fenster-Accuracy (%)','Perplexity','AP (%)','Fehlaktivierungen bei Gesten'])
    for tag,tests in data.items():
        for method,r in tests.items():
            for k,v in r['per_class'].items():
                if v['total']:
                    writer.writerow([tags[tag],method,names[k],v['total'],v['hit'],num(100*v['hit_rate'],5),v['windows'],v['correct_windows'],num(100*v['window_accuracy'],5),num(v['PPL'],6),num(100*r['AP'][k],5),v['FP_gesture_stream']])
paths=[out/f for f in ('current-head.npz','policy.json','calibration.json','accept.json','verified-final.json')]+[src/f for f in ('head551.npz','head552.npz','head553.npz','calibrated_stream.py','motion_stream.py','calibration.py','motion_features.py','ppl/policy.json','lock.json','focus.py','manifest.json','ppl/splits.json')]+[src.parent/f for f in ('three_stage/decision.joblib','three_stage/mined.joblib','three_stage/context.joblib','round100/full100.joblib','personal96/personal.py')]
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
(out/'artifact-hashes.json').write_text(json.dumps({str(p.relative_to(src.parent)):sha(p) for p in paths},indent=2))
